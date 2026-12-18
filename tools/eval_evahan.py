"""Score OCR predictions with the EvaHan 2026 task A/C metric.

Thin CLI; the metric itself lives in ``packages/heraldglyph/recog/evahan.py`` and is a
byte-for-byte port of the organisers' ``task_a_c_eva.py``.

    tools\\py-text.cmd tools\\eval_evahan.py \\
        --ref  <dataRoot>\\derived\\evahan-eval\\唐詩選玄集.ref.json \\
        --pred <dataRoot>\\derived\\evahan-eval\\唐詩選玄集.pred.json \\
        --out  reports\\evahan-tangshi-<date>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heraldpica_benchmark.evahan import evaluate_ocr  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="EvaHan 2026 task A/C 评测")
    parser.add_argument("--ref", required=True, help="参考 JSON（[{image_path, text}]）")
    parser.add_argument("--pred", required=True, help="预测 JSON（同格式）")
    parser.add_argument("--out", default="", help="报告输出路径（可选）")
    parser.add_argument("--top", type=int, default=5, help="打印多少条最差样本")
    args = parser.parse_args()

    result = evaluate_ocr(args.ref, args.pred)
    overall = result["overall_metrics"]
    data = result["data_check"]
    errors = result["error_statistics"]

    print(f"samples {data['ref_sample_count']} / matched {data['matched_sample_count']} "
          f"/ missing {data['missing_in_pred']} / extra {data['extra_in_pred']}")
    print(f"CER {overall['overall_cer']:.4f}  F1 {overall['overall_f1']:.4f}  "
          f"NED {overall['overall_ned']:.4f}  score {overall['overall_comprehensive_score']:.4f}")
    print(f"errors: missing {errors['total_missing']} / extra {errors['total_extra']} "
          f"/ wrong {errors['total_wrong']}")

    worst = sorted(result["sample_details"], key=lambda row: row["cer"], reverse=True)[:args.top]
    for row in worst:
        print(f"  CER {row['cer']:.3f} {row['image']}: "
              f"{row['ref_text'][:20]} -> {row['pred_text'][:20]}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())