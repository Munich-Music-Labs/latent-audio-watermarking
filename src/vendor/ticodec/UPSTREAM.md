# TiCodec inference source

`academicodec/models/ticodec/models.py` and `env.py` are copied from
the official [y-ren16/TiCodec](https://github.com/y-ren16/TiCodec) repository at
commit `13af0ebad99f01ebbe25ce449b7e33eebc56672e`.
The two `academicodec.utils` imports use package-relative paths so the vendored
module cannot shadow another installed `academicodec` package.

The small `academicodec/utils.py` shim contains only the two model-construction
helpers imported by the upstream model module. Their definitions are unchanged
from the same commit. The upstream repository declares the Apache 2.0 license
in its README.
