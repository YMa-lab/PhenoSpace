Installation
============

Hardware and System Requirements
--------------------------------

PhenoSpace has been tested on ``python=3.11`` and the package versions listed in
``environment.yml`` / ``requirements.txt``. PhenoSpace was developed on a single
cluster node with 32 CPU cores and 100Gb of RAM.

PhenoSpace is designed to work on all operating systems in principle. PhenoSpace
has been tested on the following systems:

- Linux: Red Hat Enterprise Linux 9.2
- macOS: Sequoia 15.0.1

Installation should take between 10-20 minutes on a standard desktop.

Recommended: conda
------------------

.. code-block:: bash

   git clone <repo-url> phenospace
   cd phenospace
   conda env create -f environment.yml      # mamba env create ... also works
   conda activate phenospace

The conda file pins ``pytorch-cuda=12.1``. If your driver needs CUDA 11.8,
edit that line in ``environment.yml`` before running ``conda env create``. For
CPU-only installs, drop the ``pytorch-cuda`` line and the ``nvidia`` channel.

Fallback: pip
-------------

.. code-block:: bash

   pip install -r requirements.txt

This route is sensitive to ``torch`` / ``torch-scatter`` / ``torch-geometric``
build ordering. If pip fails on ``torch-scatter``, install ``torch`` first
and then ``torch-scatter`` from PyG's wheel index for your exact torch + CUDA
combo (https://data.pyg.org/whl/). The conda path avoids this entirely.

Input requirements
------------------

Each ``.h5ad`` file must contain:

- ``adata.X`` -- spot x gene expression (raw counts).
- ``adata.obsm["spatial"]`` -- 2-D spatial coordinates per spot.
- ``adata.uns[label_state]`` -- the sample-level label string.

The same label space must appear across train and test folders. If you want
a fixed label-to-index mapping, pass it explicitly via ``class_dict=``.
