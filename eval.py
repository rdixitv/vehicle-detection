import argparse
import json
import statistics
import time
from pathlib import Path

from tabulate import tabulate
from ultralytics import YOLO

IMG_EXTS       = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VEHICLE_NAMES  = {"bicycle", "car", "motorcycle", "bus", "truck"}
OUT_DIR        = Path("eval_results")


# Helpers
def _print_header(title: str):
    bar = "─" * 72
    print(f"\n{bar}\n  {title}\n{bar}")


def _table(headers, rows):
    print(tabulate(rows, headers=headers, tablefmt="rounded_outline"))


def _collect_images(sources: list) -> list:
    paths = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            paths.extend(f for f in sorted(p.iterdir())
                         if f.suffix.lower() in IMG_EXTS)
        elif p.suffix.lower() in IMG_EXTS:
            paths.append(p)
    return paths


def _model_label(model_path: str) -> str:
    """Short display name: strip directory and .pt suffix."""
    return Path(model_path).stem


def _disk_mb(model_path: str) -> str:
    p = Path(model_path)
    if p.exists():
        return f"{p.stat().st_size / 1e6:.1f} MB"
    return "—"


def _param_count(model) -> str:
    try:
        params = sum(p.numel() for p in model.model.parameters())
        return f"{params / 1e6:.1f} M"
    except Exception:
        return "—"


# Core benchmark
def benchmark_model(
    model_path:   str,
    image_paths:  list,
    conf:         float = 0.25,
    iou:          float = 0.45,
    imgsz:        int   = 640,
    warmup:       int   = 3,
    runs:         int   = 10,
) -> dict:
    """
    Run inference on each image `runs` times (after `warmup` throwaway passes)
    and return timing statistics.

    Args:
        warmup:  Number of passes to discard before timing starts.
                 These let the model JIT-compile and cache allocations.
        runs:    Number of timed passes per image.
    """
    from ultralytics import YOLO

    label = _model_label(model_path)
    print(f"\n  Loading {label} …", end=" ", flush=True)
    model = YOLO(model_path)
    print("OK")

    params   = _param_count(model)
    disk     = _disk_mb(model_path)
    names    = model.names

    # Warmup
    print(f"  Warming up ({warmup} passes) …", end=" ", flush=True)
    for _ in range(warmup):
        for p in image_paths[:3]:          # only need a few images for warmup
            model(str(p), conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    print("done")

    ## Timed runs
    latencies      = []   # ms per image
    vehicle_counts = []   # detections per image

    print(f"  Timing {runs} run(s) × {len(image_paths)} image(s) …", end=" ", flush=True)
    for _ in range(runs):
        for p in image_paths:
            t0      = time.perf_counter()
            result  = model(str(p), conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
            elapsed = (time.perf_counter() - t0) * 1000   # → ms

            latencies.append(elapsed)

            # Count vehicle detections
            n_vehicles = sum(
                1 for box in result.boxes
                if names.get(int(box.cls[0]), "") in VEHICLE_NAMES
            )
            vehicle_counts.append(n_vehicles)
    print("done")

    mean_lat  = statistics.mean(latencies)
    fps       = 1000.0 / mean_lat

    return {
        "label":        label,
        "model_path":   model_path,
        "params":       params,
        "disk_mb":      disk,
        "conf":         conf,
        "imgsz":        imgsz,
        # Latency (ms)
        "mean_ms":      round(mean_lat, 2),
        "median_ms":    round(statistics.median(latencies), 2),
        "std_ms":       round(statistics.stdev(latencies) if len(latencies) > 1 else 0, 2),
        "min_ms":       round(min(latencies), 2),
        "max_ms":       round(max(latencies), 2),
        # Throughput
        "fps":          round(fps, 1),
        # Detection info
        "avg_vehicles": round(statistics.mean(vehicle_counts), 2),
        "total_images": len(image_paths) * runs,
    }


# Optional mAP evaluation
def eval_map(model_path: str, data_yaml: str, imgsz: int = 640) -> dict:
    """
    Run model.val() and return headline metrics.
    Uses conf=0.001 (standard for mAP measurement).
    """
    model   = YOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=imgsz, conf=0.001,
                        verbose=False, plots=False)
    rd = metrics.results_dict
    return {
        "mAP50":    round(rd.get("metrics/mAP50(B)",    metrics.box.map50), 4),
        "mAP50-95": round(rd.get("metrics/mAP50-95(B)", metrics.box.map),   4),
        "precision":round(rd.get("metrics/precision(B)",metrics.box.mp),    4),
        "recall":   round(rd.get("metrics/recall(B)",   metrics.box.mr),    4),
    }


# Report
def print_report(results: list, map_results: dict):

    # Speed Table
    _print_header("SPEED COMPARISON")
    speed_rows = []
    baseline_fps = results[0]["fps"] if results else 1
    for r in results:
        rel = f"{r['fps'] / baseline_fps:.2f}×"
        speed_rows.append([
            r["label"],
            r["params"],
            r["disk_mb"],
            f"{r['mean_ms']} ms",
            f"{r['median_ms']} ms",
            f"{r['std_ms']} ms",
            f"{r['min_ms']} ms",
            f"{r['max_ms']} ms",
            f"{r['fps']} FPS",
            rel,
        ])
    _table(
        ["Model", "Params", "Size", "Mean", "Median", "Std", "Min", "Max", "FPS", "vs baseline"],
        speed_rows,
    )

    ## Detection Counts
    _print_header("AVG VEHICLES DETECTED PER IMAGE")
    det_rows = [[r["label"], r["avg_vehicles"], r["conf"]] for r in results]
    _table(["Model", "Avg detections", "Conf threshold"], det_rows)

    ## mAP table
    if map_results:
        _print_header("ACCURACY (mAP)")
        map_rows = []
        for label, m in map_results.items():
            map_rows.append([
                label,
                f"{m['mAP50']*100:.2f}%",
                f"{m['mAP50-95']*100:.2f}%",
                f"{m['precision']*100:.2f}%",
                f"{m['recall']*100:.2f}%",
            ])
        _table(["Model", "mAP50", "mAP50-95", "Precision", "Recall"], map_rows)

    ## Speed vs accuracy tradeoff
    if map_results and len(results) > 1:
        _print_header("SPEED vs ACCURACY TRADEOFF")
        trade_rows = []
        for r in results:
            m = map_results.get(r["label"])
            if m:
                trade_rows.append([
                    r["label"],
                    f"{r['fps']} FPS",
                    f"{m['mAP50']*100:.2f}%",
                    f"{m['mAP50-95']*100:.2f}%",
                ])
        _table(["Model", "FPS", "mAP50", "mAP50-95"], trade_rows)

    ## Recommendation
    _print_header("RECOMMENDATION")
    fastest = max(results, key=lambda r: r["fps"])
    if map_results:
        # Score = mAP50-95 / mean_latency  (accuracy per ms)
        scored = [
            (r["label"], map_results[r["label"]]["mAP50-95"] / r["mean_ms"])
            for r in results if r["label"] in map_results
        ]
        best_tradeoff = max(scored, key=lambda x: x[1])[0] if scored else fastest["label"]
        most_accurate = max(map_results.items(), key=lambda x: x[1]["mAP50-95"])[0]
        print(f"  Fastest          : {fastest['label']}  ({fastest['fps']} FPS)")
        print(f"  Most accurate    : {most_accurate}")
        print(f"  Best FPS/mAP mix : {best_tradeoff}")
    else:
        print(f"  Fastest : {fastest['label']}  ({fastest['fps']} FPS)")
        print(f"  (Run with --data coco.yaml to also compare accuracy)")



# CLI

def build_parser():
    p = argparse.ArgumentParser(
        description="Benchmark and compare YOLOv8 model variants",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--models",  nargs="+", required=True,
                   help="Model weight files to compare  e.g. yolov8n.pt yolov8s.pt best.pt")
    p.add_argument("--images",  nargs="+", required=True,
                   help="Image files or folders to run inference on")
    p.add_argument("--data",    default=None,
                   help="Dataset YAML for mAP evaluation")
    p.add_argument("--conf",    default=0.25,  type=float,
                   help="Confidence threshold for speed benchmarking")
    p.add_argument("--iou",     default=0.45,  type=float,
                   help="NMS IoU threshold")
    p.add_argument("--imgsz",   default=640,   type=int,
                   help="Inference image size")
    p.add_argument("--runs",    default=10,    type=int,
                   help="Number of timed passes per image")
    return p


def main():
    args    = build_parser().parse_args()
    images  = _collect_images(args.images)

    if not images:
        print("[error] No images found. Check --images path.")
        raise SystemExit(1)

    print(f"\n  Models  : {args.models}")
    print(f"  Images  : {len(images)} file(s)")
    print(f"  Conf    : {args.conf}   IoU: {args.iou}   imgsz: {args.imgsz}")
    print(f"  Warmup  : {args.warmup}   Runs: {args.runs}")

    ## Speed Benchcmarks
    _print_header("RUNNING BENCHMARKS")
    results = []
    for mp in args.models:
        try:
            r = benchmark_model(
                model_path  = mp,
                image_paths = images,
                conf        = args.conf,
                iou         = args.iou,
                imgsz       = args.imgsz,
                warmup      = args.warmup,
                runs        = args.runs,
            )
            results.append(r)
        except Exception as e:
            print(f"\n  [error] Could not benchmark {mp}: {e}")

    ## mAP
    map_results = {}
    if args.data:
        _print_header("RUNNING mAP EVALUATION  (this is slow — conf=0.001)")
        for mp in args.models:
            label = _model_label(mp)
            print(f"  {label} …", end=" ", flush=True)
            try:
                map_results[label] = eval_map(mp, args.data, args.imgsz)
                print("done")
            except Exception as e:
                print(f"failed: {e}")

    ## Print report
    print_report(results, map_results)

    ## Save JSON
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {
            "conf": args.conf, "iou": args.iou,
            "imgsz": args.imgsz, "warmup": args.warmup, "runs": args.runs,
        },
        "speed":    results,
        "map":      map_results,
    }
    out = OUT_DIR / "benchmark_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\n  Full report saved → {out}\n")


if __name__ == "__main__":
    main()
