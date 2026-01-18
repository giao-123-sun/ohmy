import csv
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import imagehash


def load_truth(truth_path: str) -> dict[str, str]:
    if not os.path.exists(truth_path):
        return {}
    truth: dict[str, str] = {}
    with open(truth_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_ = (row.get("file") or "").strip()
            val = (row.get("truth") or "").strip()
            if file_:
                truth[file_] = val
    return truth


@dataclass(frozen=True)
class LibraryItem:
    name: str
    label: str
    phash_hex: str
    dhash_hex: str
    hist: np.ndarray


def _compute_hist_bgr(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def _read_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def _read_pil(path: str) -> Image.Image:
    return Image.open(path)


class ImageMatcher:
    def __init__(self, library: list[LibraryItem]):
        self.library = library

    @staticmethod
    def build_from_dir(
        library_dir: str,
        truth_map: dict[str, str],
        pattern: str = "*.*",
        require_truth: bool = True,
    ) -> "ImageMatcher":
        base = Path(library_dir)
        files = [p for p in base.glob(pattern) if p.is_file()]
        items: list[LibraryItem] = []
        for p in files:
            name = p.name
            if require_truth and name not in truth_map:
                continue
            label = truth_map.get(name, "")
            pil_img = _read_pil(str(p))
            bgr = _read_bgr(str(p))
            ph = imagehash.phash(pil_img)
            dh = imagehash.dhash(pil_img)
            hist = _compute_hist_bgr(bgr)
            items.append(
                LibraryItem(
                    name=name,
                    label=label,
                    phash_hex=str(ph),
                    dhash_hex=str(dh),
                    hist=hist,
                )
            )
        return ImageMatcher(items)

    def save_cache(self, cache_path: str) -> None:
        payload = []
        for it in self.library:
            payload.append(
                {
                    "name": it.name,
                    "label": it.label,
                    "phash_hex": it.phash_hex,
                    "dhash_hex": it.dhash_hex,
                    "hist": it.hist.astype(np.float32),
                }
            )
        with open(cache_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_cache(cache_path: str) -> "ImageMatcher":
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
        items: list[LibraryItem] = []
        for obj in payload:
            items.append(
                LibraryItem(
                    name=obj["name"],
                    label=obj["label"],
                    phash_hex=obj["phash_hex"],
                    dhash_hex=obj["dhash_hex"],
                    hist=obj["hist"],
                )
            )
        return ImageMatcher(items)

    def match_best(self, image_path: str, exclude_name: str | None = None) -> tuple[str, float, str]:
        pil_img = _read_pil(image_path)
        bgr = _read_bgr(image_path)
        target_ph = imagehash.phash(pil_img)
        target_dh = imagehash.dhash(pil_img)
        target_hist = _compute_hist_bgr(bgr)

        best_score = float("inf")
        best_label = ""
        best_name = ""

        for it in self.library:
            if exclude_name and it.name == exclude_name:
                continue
            cand_ph = imagehash.hex_to_hash(it.phash_hex)
            cand_dh = imagehash.hex_to_hash(it.dhash_hex)
            p_dist = target_ph - cand_ph
            d_dist = target_dh - cand_dh

            hist_sim = cv2.compareHist(target_hist, it.hist, cv2.HISTCMP_CORREL)
            hist_dist = 1.0 - max(0.0, float(hist_sim))

            score = float(p_dist + d_dist) + (hist_dist * 20.0)
            if score < best_score:
                best_score = score
                best_label = it.label
                best_name = it.name

        return best_label, best_score, best_name

