import os
from trainer import FedTrainer
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
from utils import *
from config import *
from data import SampleGenerator
from itertools import product

config = get_config()

SEARCH_SPACE = {
    "proxy_to_big_weight": [1, 3, 10],
}

search_keys = list(SEARCH_SPACE.keys())
param_settings = list(product(*[SEARCH_SPACE[k] for k in search_keys]))

for setting_idx, param in enumerate(param_settings):
    trial_config = dict(config)
    for k, v in zip(search_keys, param):
        trial_config[k] = v

    pseudo_name = os.path.splitext(trial_config['pseudo_file'])[0]
    lr_name = str(trial_config['proxy_to_big_temp']).replace('.', 'p')
    title = (
        f"proxy_to_big_weight{trial_config['proxy_to_big_weight']}"
    )

    folder_path = f"./grid_search_result/{title}"
    trial_config['folder_path'] = folder_path
    trial_config['title'] = title
    os.makedirs(folder_path, exist_ok=True)

    seed_all(trial_config['seed'])

    trainer = FedTrainer(trial_config)

    initLogging(trial_config)
    logging.info(trial_config)

    rating, user_id_mapping, item_id_mapping = load_data(trial_config)
    real_rating = rating[rating['is_pseudo'] == 0]
    trainer.interactions_client = calculate_interactions_clients(real_rating)
    trainer.user_id_mapping = user_id_mapping
    trainer.item_id_mapping = item_id_mapping

    total_interactions = sum(trainer.interactions_client.values())
    trainer.clients_weight = {k: v / total_interactions for k, v in trainer.interactions_client.items()}

    trainer.big_client_list = [k for k, v in trainer.interactions_client.items() if v >= trial_config['split_point']]
    trainer.small_client_list = [k for k, v in trainer.interactions_client.items() if v < trial_config['split_point']]

    big_total_interactions = sum([v for k, v in trainer.interactions_client.items() if k in trainer.big_client_list])
    small_total_interactions = sum(
        [v for k, v in trainer.interactions_client.items() if k in trainer.small_client_list])

    trainer.big_clients_weight = {k: v / big_total_interactions for k, v in trainer.interactions_client.items() if
                                  k in trainer.big_client_list}
    trainer.small_clients_weight = {k: v / small_total_interactions for k, v in trainer.interactions_client.items() if
                                    k in trainer.small_client_list}

    trainer.semantic_emb = readNPY(trial_config['dataset'], trial_config['semantic_high_dim'])

    sample_generator = SampleGenerator(config=trial_config, ratings=rating)

    trainer.big_client_test_neg_item = trainer.pack_big_client_test_neg_item(sample_generator.test_data)

    detect_param_change(trial_config)

    test_recalls, test_ndcgs, final_test_round = trainer.run_experiment(trial_config, sample_generator)

    save_log_result(trial_config, test_recalls, test_ndcgs, final_test_round)
