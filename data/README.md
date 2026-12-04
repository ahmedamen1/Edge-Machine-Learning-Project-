# Downloaded data

Raw arrays are not included in Git. The standalone final notebooks download the original `hera.npz` and verify its hash. For Kaggle offline use, attach that original archive as an input dataset.

Repository-based notebooks use `capstone/data/hera.py`. It downloads the original archive from the course data release, with a fallback to the Mesarcik et al. Zenodo record. Its default grouped protocol uses 341/49/96 maps. The final standalone budget notebooks embed a separate audited 340/49/97 balanced partition.

Set `FASTML_DATA` before importing the loader to store the dataset elsewhere. Leave `FASTML_SYNTHETIC` and `FASTML_FAST` unset for real experiments.

Source: Mesarcik et al., [Zenodo 6724065](https://doi.org/10.5281/zenodo.6724065), CC BY 4.0.
