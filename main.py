import os
import re
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pytesseract
import csv
import base64
import mimetypes
import imagehash


def set_tesseract_cmd(tess_path: str | None) -> None:
    if tess_path:
        pytesseract.pytesseract.tesseract_cmd = tess_path
        return
    env_path = os.getenv("TESSERACT_CMD")
    if env_path:
        pytesseract.pytesseract.tesseract_cmd = env_path
        return
    default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_path):
        pytesseract.pytesseract.tesseract_cmd = default_path


def preprocess_basic(image: np.ndarray) -> np.ndarray:
    dst = cv2.pyrMeanShiftFiltering(image, sp=10, sr=150)
    gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    erode = cv2.erode(binary, None, iterations=2)
    dilate = cv2.dilate(erode, None, iterations=1)
    result = cv2.bitwise_not(dilate)
    return result


def preprocess_blue(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array([90, 60, 60], dtype=np.uint8)
    upper = np.array([140, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    dilated = cv2.dilate(opened, kernel, iterations=1)
    result = cv2.bitwise_not(dilated)
    return result


def score_text(text: str) -> int:
    clean = re.sub(r"[^A-Za-z0-9]", "", text)
    return len(clean)


def recognize(image: np.ndarray, whitelist: str, psm: int) -> str:
    cfg = f"--psm {psm} -c tessedit_char_whitelist={whitelist}"
    img = Image.fromarray(image)
    text = pytesseract.image_to_string(img, config=cfg, lang="eng")
    return re.sub(r"\s+", "", text)


def recognize_captcha(img_path: str, whitelist: str, psm: int) -> str:
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(img_path)
    a = preprocess_basic(image)
    b = preprocess_blue(image)
    ta = recognize(a, whitelist, psm)
    tb = recognize(b, whitelist, psm)
    sa = score_text(ta)
    sb = score_text(tb)
    return ta if sa >= sb else tb


def _to_data_url(path: str, enhance: bool = False) -> str:
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = "image/png"
        
    if enhance:
        # Load image and resize (2x) with bicubic interpolation + unsharp masking
        img = cv2.imread(path)
        if img is not None:
            h, w = img.shape[:2]
            img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            # Gaussian blur for unsharp masking
            gaussian = cv2.GaussianBlur(img, (0, 0), 3)
            img = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)
            
            _, buffer = cv2.imencode(".png", img)
            b64 = base64.b64encode(buffer).decode("ascii")
            return f"data:image/png;base64,{b64}"

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_boxed_content(text: str) -> str:
    pattern = r"\\boxed\{(.*?)\}"
    match = re.search(pattern, text)
    if match:
        return match.group(1).strip()
    return re.sub(r"[^A-Za-z0-9]", "", text)


class ImageMatcher:
    def __init__(self, library_dir: str, truth_map: dict[str, str], enhance: bool = False, debug: bool = False):
        self.library = []
        self.enhance = enhance
        self.debug = debug
        print(f"Building Match Library from {library_dir}...")
        
        if self.debug:
            print(f"Truth Map keys (sample): {list(truth_map.keys())[:5]}")
        
        files = list(Path(library_dir).glob("*.png"))  # Assume png for now, can extend
        if self.debug:
            print(f"Found {len(files)} png files in {library_dir}")
        
        for p in files:
            # Normalize key for matching
            key = p.name
            if key not in truth_map:
                if self.debug:
                    print(f"Warning: {key} not in truth map")
                continue
            
            try:
                # Load image
                pil_img = Image.open(p)
                cv_img = cv2.imread(str(p))
                
                if cv_img is None:
                    if self.debug:
                        print(f"Error: Failed to load {p} with cv2")
                    continue

                # Compute Hashes
                phash = imagehash.phash(pil_img)
                dhash = imagehash.dhash(pil_img)
                
                # Compute Color Histogram (HSV)
                hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                
                self.library.append({
                    "name": p.name,
                    "label": truth_map[key],
                    "phash": phash,
                    "dhash": dhash,
                    "hist": hist
                })
            except Exception as e:
                if self.debug:
                    print(f"Skipping {p.name}: {e}")
        print(f"Library built with {len(self.library)} images.")

    def find_best_match(self, target_path: str, exclude_name: str | None = None) -> tuple[str, float, str]:
        pil_img = Image.open(target_path)
        cv_img = cv2.imread(target_path)
        
        target_phash = imagehash.phash(pil_img)
        target_dhash = imagehash.dhash(pil_img)
        
        hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
        target_hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv2.normalize(target_hist, target_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        
        best_score = float("inf")
        best_label = ""
        best_match_file = ""
        
        for item in self.library:
            if exclude_name and item["name"] == exclude_name:
                continue
                
            # Hamming Distances
            p_dist = target_phash - item["phash"]
            d_dist = target_dhash - item["dhash"]
            
            # Histogram Correlation (1.0 is perfect match, -1.0 is inverse)
            # We convert to a distance: 0 is perfect, 1 is bad
            hist_sim = cv2.compareHist(target_hist, item["hist"], cv2.HISTCMP_CORREL)
            hist_dist = 1.0 - max(0, hist_sim)
            
            # Weighted Score (Lower is better)
            # pHash and dHash are usually < 10 for similar images.
            # hist_dist is 0.0-1.0. We scale it up to be impactful.
            # Heuristic: Hash distance of 1 is roughly equivalent to 5% histogram difference
            final_score = p_dist + d_dist + (hist_dist * 20)
            
            if final_score < best_score:
                best_score = final_score
                best_label = item["label"]
                best_match_file = item["name"]
        
        return best_label, best_score, best_match_file


def recognize_openrouter(img_path: str, model: str, site_url: str | None, site_name: str | None, prompt: str | None = None, enhance: bool = False) -> str:
    from openai import OpenAI
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("missing OPENROUTER_API_KEY")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    headers = {}
    if site_url:
        headers["HTTP-Referer"] = site_url
    if site_name:
        headers["X-Title"] = site_name
    data_url = _to_data_url(img_path, enhance=enhance)
    
    if not prompt:
        prompt = "Read the captcha in the image. Return the result inside \\boxed{}. Do not include spaces or other text."
        
    completion = client.chat.completions.create(
        extra_headers=headers,
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )
    text = completion.choices[0].message.content or ""
    return extract_boxed_content(text)


def load_truth(truth_path: str) -> dict[str, str]:
    truth = {}
    if not os.path.exists(truth_path):
        return truth
    with open(truth_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            truth[row["file"]] = row["truth"].strip()
    return truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image")
    parser.add_argument("--dir")
    parser.add_argument("--pattern", default="*.png")
    parser.add_argument("--out", default=None)
    parser.add_argument("--tesseract", default=None)
    parser.add_argument("--psm", type=int, default=8)
    parser.add_argument("--whitelist", default="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    parser.add_argument("--use_openrouter", action="store_true")
    parser.add_argument("--or_model", default="qwen/qwen3-vl-235b-a22b-instruct")
    parser.add_argument("--or_site_url", default=os.getenv("OPENROUTER_SITE_URL"))
    parser.add_argument("--or_site_name", default=os.getenv("OPENROUTER_SITE_NAME"))
    parser.add_argument("--or_prompt", default=None)
    parser.add_argument("--enhance", action="store_true", help="Enhance image resolution (2x) and sharpness before sending to OpenRouter")
    parser.add_argument("--truth", default="truth.csv")
    parser.add_argument("--match", action="store_true", help="Use image matching instead of OCR")
    parser.add_argument("--library", default=None, help="Directory containing labeled reference images (defaults to --dir if not set)")
    parser.add_argument("--exclude_self", action="store_true", help="Exclude same filename when matching (leave-one-out evaluation)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    truth_map = load_truth(args.truth) if args.dir else {}
    correct_count = 0
    lazy_correct_count = 0
    total_count = 0
    
    matcher = None
    if args.match:
        lib_dir = args.library if args.library else args.dir
        if not lib_dir:
            raise SystemExit("Must provide --library or --dir for matching mode")
        
        # Use global truth map if available, or try to load from library dir if not
        if not truth_map and os.path.exists(os.path.join(lib_dir, "truth.csv")):
            matcher = ImageMatcher(lib_dir, load_truth(os.path.join(lib_dir, "truth.csv")), debug=args.debug)
        else:
            matcher = ImageMatcher(lib_dir, truth_map, debug=args.debug)

    if args.match:
        if args.dir:
            files = list(Path(args.dir).glob(args.pattern))
            def sort_key(p: Path):
                m = re.findall(r"\d+", p.stem)
                return int(m[0]) if m else p.stem
            files.sort(key=sort_key)
            results = []
            print(f"{'File':<15} {'Truth':<10} {'Pred':<10} {'Status':<9} {'Score':<8} {'MatchFile'}")
            print("-" * 65)
            
            for p in files:
                exclude_name = p.name if args.exclude_self else None
                t, score, match_file = matcher.find_best_match(str(p), exclude_name=exclude_name)
                
                truth_val = truth_map.get(p.name, "")
                status = ""
                if truth_val:
                    total_count += 1
                    if t == truth_val:
                        correct_count += 1
                        lazy_correct_count += 1
                        status = "OK"
                    elif t.lower() == truth_val.lower():
                        lazy_correct_count += 1
                        status = "LAZY_OK"
                    else:
                        status = "FAIL"
                
                print(f"{p.name:<15} {truth_val:<10} {t:<10} {status:<9} {score:.2f}     {match_file}")
                results.append((p.name, truth_val, t, f"{score:.2f}", match_file, status))
            
            if total_count > 0:
                acc = (correct_count / total_count) * 100
                lazy_acc = (lazy_correct_count / total_count) * 100
                print("-" * 65)
                print(f"Accuracy: {correct_count}/{total_count} ({acc:.2f}%)")
                print(f"Lazy Accuracy: {lazy_correct_count}/{total_count} ({lazy_acc:.2f}%)")
                
            if args.out:
                with open(args.out, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["file", "truth", "prediction", "score", "match_source", "status"])
                    w.writerows(results)
                    
        elif args.image:
            label, score, match_file = matcher.find_best_match(args.image)
            print(f"Match: {label} (Score: {score:.2f} from {match_file})")
        else:
             raise SystemExit("missing --image or --dir")

    elif args.use_openrouter:
        if args.dir:
            files = list(Path(args.dir).glob(args.pattern))
            def sort_key(p: Path):
                m = re.findall(r"\d+", p.stem)
                return int(m[0]) if m else p.stem
            files.sort(key=sort_key)
            results = []
            print(f"{'File':<15} {'Truth':<10} {'Pred':<10} {'Status'}")
            print("-" * 55)
            for p in files:
                try:
                    t = recognize_openrouter(str(p), args.or_model, args.or_site_url, args.or_site_name, args.or_prompt, args.enhance)
                except Exception as e:
                    t = f"ERROR:{e.__class__.__name__}"
                
                truth_val = truth_map.get(p.name, "")
                status = ""
                if truth_val:
                    total_count += 1
                    if t == truth_val:
                        correct_count += 1
                        lazy_correct_count += 1
                        status = "OK"
                    elif t.lower() == truth_val.lower():
                        lazy_correct_count += 1
                        status = "LAZY_OK"
                    else:
                        status = "FAIL"
                
                print(f"{p.name:<15} {truth_val:<10} {t:<10} {status}")
                results.append((p.name, truth_val, t, status))
            
            if total_count > 0:
                acc = (correct_count / total_count) * 100
                lazy_acc = (lazy_correct_count / total_count) * 100
                print("-" * 55)
                print(f"Accuracy: {correct_count}/{total_count} ({acc:.2f}%)")
                print(f"Lazy Accuracy: {lazy_correct_count}/{total_count} ({lazy_acc:.2f}%)")

            if args.out:
                with open(args.out, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["file", "truth", "prediction", "status"])
                    w.writerows(results)
        elif args.image:
            print(recognize_openrouter(args.image, args.or_model, args.or_site_url, args.or_site_name, args.or_prompt, args.enhance))
        else:
            raise SystemExit("missing --image or --dir")
    else:
        set_tesseract_cmd(args.tesseract)
        if args.dir:
            files = list(Path(args.dir).glob(args.pattern))
            def sort_key(p: Path):
                m = re.findall(r"\d+", p.stem)
                return int(m[0]) if m else p.stem
            files.sort(key=sort_key)
            results = []
            print(f"{'File':<15} {'Truth':<10} {'Pred':<10} {'Status'}")
            print("-" * 55)
            for p in files:
                try:
                    t = recognize_captcha(str(p), args.whitelist, args.psm)
                except Exception as e:
                    t = f"ERROR:{e.__class__.__name__}"
                
                truth_val = truth_map.get(p.name, "")
                status = ""
                if truth_val:
                    total_count += 1
                    if t == truth_val:
                        correct_count += 1
                        lazy_correct_count += 1
                        status = "OK"
                    elif t.lower() == truth_val.lower():
                        lazy_correct_count += 1
                        status = "LAZY_OK"
                    else:
                        status = "FAIL"
                
                print(f"{p.name:<15} {truth_val:<10} {t:<10} {status}")
                results.append((p.name, truth_val, t, status))
            
            if total_count > 0:
                acc = (correct_count / total_count) * 100
                lazy_acc = (lazy_correct_count / total_count) * 100
                print("-" * 55)
                print(f"Accuracy: {correct_count}/{total_count} ({acc:.2f}%)")
                print(f"Lazy Accuracy: {lazy_correct_count}/{total_count} ({lazy_acc:.2f}%)")

            if args.out:
                with open(args.out, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["file", "truth", "prediction", "status"])
                    w.writerows(results)
        elif args.image:
            text = recognize_captcha(args.image, args.whitelist, args.psm)
            print(text)
        else:
            raise SystemExit("missing --image or --dir")


if __name__ == "__main__":
    main()
