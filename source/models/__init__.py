from omegaconf import DictConfig

try:
    from .transformer import GraphTransformer
except ModuleNotFoundError:
    GraphTransformer = None

def model_factory(config: DictConfig):
    if config.model.name in ["LogisticRegression", "SVC"]:
        return None
    return eval(config.model.name)(config).cuda()