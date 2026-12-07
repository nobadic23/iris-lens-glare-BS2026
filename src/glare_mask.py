import iris
from iris.io.dataclasses import NoiseMask

# Maska odsjaja za sliku koja se trenutno obrađuje (postavlja se prije svakog pokretanja).
CURRENT_MASK = None


class ExternalGlareMask(iris.SpecularReflectionDetection):
    """
    Zamjena za open-iris korak koji traži odsjaje.
    Kao i original izuzima piksele svjetlije od 254, ali uz njih izuzima
    i područje koje je pronašla naša funkcija detect_glare.
    """

    def run(self, ir_image):
        mask = super().run(ir_image).mask
        if CURRENT_MASK is not None:
            mask = mask | CURRENT_MASK
        return NoiseMask(mask=mask)


def make_pipeline():
    """open-iris pipeline u kojem je korak za odsjaje zamijenjen našim."""
    with open(iris.IRISPipeline.DEFAULT_PIPELINE_CFG_PATH, encoding="utf-8") as f:
        config = f.read()
    config = config.replace("class_name: iris.SpecularReflectionDetection",
                            "class_name: glare_mask.ExternalGlareMask")
    return iris.IRISPipeline(config=config)