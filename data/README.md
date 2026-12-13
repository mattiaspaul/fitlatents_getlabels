# Data

`jsrt_scr_labels_256.npz` contains the 256×256 label maps of the 247 JSRT chest radiographs, exactly as used in
the paper:

| key | content |
|---|---|
| `labels` | uint8 [247, 256, 256]: 0 background, 1 right lung, 2 left lung, 3 right clavicle, 4 left clavicle, 5 heart (patient right = image left) |
| `names` | JSRT image names in SCR fold order (fold1: odd-numbered images, then fold2: even-numbered images) |
| `sha256` | checksum of `labels`, checked by `prepare_jsrt.py` |

**Source and licence.** The labels are derived from the SCR database: B. van Ginneken, M. B. Stegmann, M. Loog,
*Segmentation of anatomical structures in chest radiographs using supervised methods: a comparative study on a public
database*, Med Image Anal 10(1):19–40, 2006. The database is distributed at https://doi.org/10.5281/zenodo.7056076
under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).

**Changes made:** the five SCR structure masks per image (1024×1024) were resampled to 256×256 and merged into one
label map. Lungs and heart were drawn first, then the clavicles on top, so that the clavicles overrule the lung
fields where they overlap. This file is distributed under the same CC BY 4.0 licence.

**Images.** The JSRT radiographs are not included and must be obtained from http://db.jsrt.or.jp/eng.php. Running
`prepare_jsrt.py --jsrt <folder with the .IMG files>` combines them with these labels into
`data/jsrt_img_and_seg.pth`.
