import argparse
import time
from pathlib import Path

from base.extract_docs import extract_document, init_ocr_engine, save_result


def main():
    parser = argparse.ArgumentParser(description="Multi-page OCR extractor")
    parser.add_argument("input_path", type=str, help="Path to PDF or image file")
    parser.add_argument("--output-dir", type=str, default="my_results", help="Directory to save outputs")
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default=None, help="Force CPU or CUDA")
    args = parser.parse_args()

    print(f"Starting extraction for: {args.input_path}")
    engine, device = init_ocr_engine(force_device=args.device)
    print(f"Engine loaded on: {device}")

    t0 = time.perf_counter()
    result = extract_document(args.input_path, ocr_engine=engine, device=device)
    total = time.perf_counter() - t0

    n_ocr   = sum(p.method == "ocr"        for p in result.pages)
    n_txt   = sum(p.method == "text_layer" for p in result.pages)
    n_blank = sum(p.method == "blank"      for p in result.pages)

    print(f"\n{len(result.pages)} pages | {n_ocr} OCR | {n_txt} text layer | {n_blank} blank | {total:.2f}s total on {result.device}")

    json_path, txt_path = save_result(result, out_dir=args.output_dir)
    print(f"Saved: {json_path} and {txt_path}")


if __name__ == "__main__":
    main()