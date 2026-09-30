# Attribution and distribution notice

This is a research code bundle with components under different terms. No blanket
MIT/Apache or commercial-use license is granted to the complete bundle. The
project authors must confirm their chosen license and rights to redistribute
model-derived code and weights before public release.

- `utils.py` preserves the Neural Holography CC BY-NC 4.0 notice and citation:
  Y. Peng, S. Choi, N. Padmanaban, G. Wetzstein, *Neural Holography with
  Camera-in-the-loop Training*, ACM TOG / SIGGRAPH Asia 2020.
  https://github.com/computational-imaging/neural-holography
- The CDHNet implementation is extracted from the research workspace's
  `model.py`, with the active generator path unchanged. Cite the corresponding
  original network papers (including JPEG-Inspired Cloud-Edge Holography for
  CDHNet). Original architecture/weight redistribution terms must be retained.
- `pytorch_prototyping.py` retains its original source comments and references.
- `ASM.py` preserves the original author/publication header.
- VVenC/VVdeC are not relicensed or shipped as prebuilt executables. The build
  script obtains pinned upstream repositories with their own licenses.
- DIV2K examples `0882.png` (butterfly) and `0900.png` (car) are supplied in this
  local research bundle at the user's request. The official dataset is made
  available for academic research only and image copyrights remain with their
  original owners. Inclusion here does not grant redistribution/commercial rights.
  Confirm permission before publicly redistributing the image files; alternatively
  remove them from the public repository and direct users to the official data.
  https://data.vision.ee.ethz.ch/cvl/DIV2K/
  Cite E. Agustsson and R. Timofte, *NTIRE 2017 Challenge on Single Image
  Super-Resolution: Dataset and Study*, CVPR Workshops 2017, and the applicable
  challenge report as requested by the dataset authors.

This bundle has not been uploaded or published by the assistant.
