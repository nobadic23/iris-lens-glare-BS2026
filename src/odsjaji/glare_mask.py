import iris
from iris.io.dataclasses import NoiseMask

# Maska odsjaja za sliku koja se trenutno obrađuje.
CURRENT_MASK = None


class ExternalGlareMask(iris.SpecularReflectionDetection):

    def run(self, ir_image):
        mask = super().run(ir_image).mask
        if CURRENT_MASK is not None:
            mask = mask | CURRENT_MASK
        return NoiseMask(mask=mask)


def make_pipeline():
    with open(iris.IRISPipeline.DEFAULT_PIPELINE_CFG_PATH, encoding="utf-8") as f:
        config = f.read()

    config = config.replace(
        "class_name: iris.SpecularReflectionDetection",
        f"class_name: {__name__}.ExternalGlareMask"
    )

    return iris.IRISPipeline(config=config)