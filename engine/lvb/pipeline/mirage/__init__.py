"""Mirage: the local vision backbone.

One small model (51M parameters, ~22 MB quantised) does four jobs here:

* OCR            - tiled text detection plus the model's own character reader
* scene          - a short description of what the image is
* objects        - named objects with boxes and coarse positions
* relations      - which object is attached to / inside / next to which

The runtime is fully local. Weights are downloaded once by `cactus-compute`
and cached; after that the engine works offline.
"""
