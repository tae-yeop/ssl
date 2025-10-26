from distiller import get_yolo_model, SimCLRTrainer
from lightly.data import LightlyDataset

yolo = get_yolo_model(f'{config.model}')
print(type(yolo.model))
ssl_trainer = SimCLRTrainer(fabric=fabric, config=config, model=yolo)
ssl_trainer.train()
