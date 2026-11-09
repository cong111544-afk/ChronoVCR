import argparse
import anndata as ad

from chronovcr.preprocessing import prepare_tc_inputs, print_input_qc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    adata = ad.read_h5ad(args.input)
    prepare_tc_inputs(adata)
    print_input_qc(adata)

    if args.output:
        adata.write_h5ad(args.output, compression="gzip")
        print("Prepared input written to:", args.output)


if __name__ == "__main__":
    main()
