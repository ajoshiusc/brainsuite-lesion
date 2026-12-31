from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import process_subject


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="brainsuite-lesion",
        description="Inpaint a lesion with StrokeFill3D, then run BrainSuite CSE + SVReg.",
        epilog="Arguments after '--' are passed to svreg_runall (e.g. -- -U -V1).",
    )
    p.add_argument("--image", type=Path, required=True, help="T1w image with the lesion")
    p.add_argument("--lesion-mask", type=Path, required=True,
                   help="lesion mask in the physical space of the T1")
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--subject", default=None, help="subject ID (default: T1 file stem)")
    p.add_argument("--brainsuite-dir", default=None,
                   help="BrainSuite install dir (or set BrainSuiteDir)")
    p.add_argument("--skip-inpaint", action="store_true", help="reuse an existing inpainted T1")
    p.add_argument("--strokefill-arg", action="append", default=[], metavar="ARG",
                   help="extra argument for strokefill-inpaint (repeatable), e.g. --strokefill-arg=--dilation=3")
    args, svreg_args = p.parse_known_args(argv)
    svreg_args = [a for a in svreg_args if a != "--"]
    subject = args.subject or args.image.name.split(".")[0]
    out = process_subject(
        args.image, args.lesion_mask, args.outdir, subject,
        brainsuite_dir=args.brainsuite_dir, strokefill_args=args.strokefill_arg,
        svreg_args=svreg_args, skip_inpaint=args.skip_inpaint,
    )
    print(f"Done. BrainSuite outputs: {out}")


if __name__ == "__main__":
    main()
