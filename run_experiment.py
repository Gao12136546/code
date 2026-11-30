import hashlib
import os
import pickle

from trainer import FedTrainer

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from utils import *
from config import *
from data import SampleGenerator

config = get_config()
print(config)
config["title"] = f"FedNCF_{config['dataset']}"
config['folder_path'] = f"./log"

seed_all(config['seed'])

trainer = FedTrainer(config)

initLogging(config)
logging.info(config)

rating, user_id_mapping, item_id_mapping = load_data(config)
real_rating = rating[rating['is_pseudo'] == 0]
trainer.interactions_client = calculate_interactions_clients(real_rating)
trainer.user_id_mapping = user_id_mapping
trainer.item_id_mapping = item_id_mapping

total_interactions = sum(trainer.interactions_client.values())
trainer.clients_weight = { k : v / total_interactions for k,v in trainer.interactions_client.items()}

trainer.big_client_list = [k for k,v in trainer.interactions_client.items() if v >= config['split_point']]
trainer.small_client_list = [k for k,v in trainer.interactions_client.items() if v < config['split_point']]

big_total_interactions = sum([v for k,v in trainer.interactions_client.items() if k in trainer.big_client_list])
small_total_interactions = sum([v for k,v in trainer.interactions_client.items() if k in trainer.small_client_list])

trainer.big_clients_weight = { k : v / big_total_interactions for k,v in trainer.interactions_client.items() if k in trainer.big_client_list}
trainer.small_clients_weight = { k : v / small_total_interactions for k,v in trainer.interactions_client.items() if k in trainer.small_client_list}

trainer.semantic_emb = readNPY(config['dataset'], config['semantic_high_dim'])

sample_generator = SampleGenerator(config=config, ratings=rating)

trainer.big_client_test_neg_item = trainer.pack_big_client_test_neg_item(sample_generator.test_data)

detect_param_change(config)

test_recalls, test_ndcgs, final_test_round = trainer.run_experiment(config, sample_generator)

save_log_result(config, test_recalls, test_ndcgs, final_test_round)


