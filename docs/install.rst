************
Installation
************


Installing Doppler
==================


The easiest way to install |Doppler| is using pip:

.. code-block:: bash

    pip install thedoppler

To get the very lastest version:

.. code-block:: bash

    pip install git+https://github.com/dnidever/doppler



Dependencies
============

|Doppler| requires Python 3.9 or later.  Here are the required packages.  Most of them can be pip installed.

- numpy
- scipy
- astropy
- matplotlib
- `annieslasso <https://github.com/andycasey/AnniesLasso>`_
- `dlnpyutils <https://github.com/dnidever/dlnpyutils>`_
- emcee
- corner
- dill
- gdown

Model files
===========

The Cannon and Payne model files are too large for the package and are downloaded automatically (with ``gdown``)
into the ``doppler/data/`` directory the first time they are needed.  To download them ahead of time, e.g. before
running on a cluster node without internet access:

.. code-block:: python

    from doppler import utils
    utils.download_data()

To run the tests you also need ``pytest``; see :doc:`testing`.
