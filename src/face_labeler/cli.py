import argparse
from pathlib import Path

from .workflows.export import export_workspace
from .workflows.extraction import extract_folder
from .workflows.labeling import run_cluster, run_propagate, run_reset


def run_server(args) -> None:
    import uvicorn

    from .web.app import build_app

    uvicorn.run(
        build_app(
            Path(args.input_folder).resolve(),
            Path(args.workspace).resolve(),
            args.low_thresh,
            args.high_thresh,
            args.top_k,
        ),
        host="127.0.0.1",
        port=args.port,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cluster-first face labeling workflow.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("--input_folder", required=True)
    extract.add_argument("--workspace", required=True)
    extract.add_argument("--min_store_size", type=int, default=24)
    extract.add_argument("--backend", choices=["auraface", "insightface"], default="insightface")
    extract.add_argument("--model_name", default="buffalo_l")
    extract.add_argument("--det_thresh", type=float, default=0.4)
    extract.add_argument("--det_size", type=int, nargs=2, default=(640, 640))
    extract.add_argument("--ctx_id", type=int, default=-1)
    extract.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "face-embeddings")

    cluster = sub.add_parser("cluster", help="Two-stage constrained clustering (UPGMA + Signed Leiden CPM)")
    cluster.add_argument("--workspace", required=True)
    cluster.add_argument("--distance_threshold", type=float, default=0.42, help="Stage 1 UPGMA cosine distance cutoff")
    cluster.add_argument("--min_sim", type=float, default=0.44, help="Stage 2 Leiden positive-edge cosine similarity floor")
    cluster.add_argument("--resolution", type=float, default=0.15, help="Stage 2 Leiden CPM resolution parameter")
    cluster.add_argument("--min_face_size", type=int, default=48, help="Minimum bounding-box short side (px) to cluster")
    cluster.add_argument("--min_det_score", type=float, default=0.5, help="Minimum detector confidence score to cluster")

    serve = sub.add_parser("serve")
    serve.add_argument("--input_folder", required=True)
    serve.add_argument("--workspace", required=True)
    serve.add_argument("--low_thresh", type=float, default=0.32)
    serve.add_argument("--high_thresh", type=float, default=0.50)
    serve.add_argument("--top_k", type=int, default=3)
    serve.add_argument("--port", type=int, default=8000)

    propagate = sub.add_parser("propagate")
    propagate.add_argument("--workspace", required=True)
    propagate.add_argument("--high_thresh", type=float, default=0.50)
    propagate.add_argument("--top_k", type=int, default=3)

    reset = sub.add_parser("reset", help="Clear all labels while keeping face embeddings")
    reset.add_argument("--workspace", required=True)
    reset.add_argument(
        "--yes",
        action="store_true",
        required=True,
        help="Confirm that all labels in the workspace should be cleared",
    )

    export = sub.add_parser("export")
    export.add_argument("--workspace", required=True)
    export.add_argument("--output_npz", required=True)
    export.add_argument("--output_labels", default=None)
    export.add_argument("--input_folder", default=None, help="Photo root used to build full_path (defaults to the folder recorded during extract)")
    export.add_argument("--include_auto", action="store_true")

    args = parser.parse_args(argv)
    handlers = {
        "extract": extract_folder,
        "cluster": run_cluster,
        "serve": run_server,
        "propagate": run_propagate,
        "reset": run_reset,
        "export": export_workspace,
    }
    handlers[args.cmd](args)


if __name__ == "__main__":
    main()
