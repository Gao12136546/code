import argparse
import json
import torch
import logging
import numpy as np
import pandas as pd
import random
import os
import datetime
import math
import torch.nn.functional as F
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path
from config import boolean_string


# Hyper params
def use_cuda(enabled, device_id=0):
    if enabled:
        assert torch.cuda.is_available(), 'CUDA is not available'
        torch.cuda.set_device(device_id)


# Compute the mean and variance of intermediate features.
def compute_distribution_feature(feature, eps=1e-8):
    mu = feature.mean(dim=0)
    var = feature.var(dim=0, unbiased=False)
    var = var + eps
    return mu, var



def binary_logits_kd_loss(student_logits, teacher_logits, T, eps=1e-7):
    """
    Soft distillation loss for binary recommendation.

    student_prob: predictions from the large client model.
    teacher_prob: predictions from the proxy.
    T: distillation temperature.
    """

    student_logits = student_logits.view(-1)
    teacher_logits = teacher_logits.view(-1).detach()

    # Apply temperature scaling.
    student_prob = torch.sigmoid(student_logits / T).clamp(eps, 1.0 - eps)
    teacher_prob = torch.sigmoid(teacher_logits / T).clamp(eps, 1.0 - eps)

    kd_loss = (
        teacher_prob * (torch.log(teacher_prob) - torch.log(student_prob))
        +
        (1.0 - teacher_prob)
        * (torch.log(1.0 - teacher_prob) - torch.log(1.0 - student_prob))
    )

    return kd_loss.mean() * (T ** 2)

def listwise_softmax_kd_loss(student_logits, teacher_logits, T):
    """
    student_logits: [B, 1] or [B]
    teacher_logits: [B, 1] or [B]
    B is the number of candidate items for one user, e.g., one positive and 99 negatives.
    """

    student_logits = student_logits.view(-1)
    teacher_logits = teacher_logits.view(-1).detach()

    teacher_prob = F.softmax(teacher_logits / T, dim=0)
    student_log_prob = F.log_softmax(student_logits / T, dim=0)

    loss = F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction='sum'
    ) * (T ** 2)

    return loss

def initLogging(config):
    """Init for logging
    """
    path = config['folder_path']
    current_time = datetime.datetime.now().strftime(f'{config["title"]}_%Y-%m-%d %H-%M-%S')
    logFilename = os.path.join(path, current_time+'.txt')

    logging.basicConfig(
                    level    = logging.DEBUG,
                    format='%(asctime)s-%(levelname)s-%(message)s',
                    datefmt  = '%y-%m-%d %H:%M',
                    handlers=[
                        logging.FileHandler(logFilename, mode='w', encoding='utf-8'),
                        logging.StreamHandler()
                    ],
                    force=True
    )
    logger = logging.getLogger()
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.setLevel(logging.INFO)


def load_data(config):
    # Load Data
    dataset_dir = "./data/" + config['dataset'] + "/" + "ratings.dat"
    if config['dataset'] == "ml-1m":
        rating = pd.read_csv(dataset_dir, sep='::', header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif config['dataset'] == "ml-100k":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif config['dataset'] == "baby" or config['dataset'] == "baby_10" or config['dataset'] == "baby_15" or config['dataset'] == "baby_20" or config['dataset'] == "baby_25":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "sjy-baby":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "beauty":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "sports_and_outdoors":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "toys_and_games":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "digital_music":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "cDs_and_Vinyl":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "clothing_Shoes_and_Jewelry":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "electronics":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "movies_and_TV":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "citeulike-a":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')

    rating['is_pseudo'] = 0

    # Build IDs from real data only. Pseudo interactions are not allowed to
    # introduce new users/items or change the small/big-client partition.
    if config['dataset'] != "ali-ads":
        user_id = rating[['uid']].drop_duplicates().reindex()
        user_id['userId'] = np.arange(len(user_id))
        item_id = rating[['mid']].drop_duplicates()
        item_id['itemId'] = np.arange(len(item_id))

        if config['pseudo_phrase']:
            pseudo_path = Path("./data") / config['dataset'] / config['pseudo_file']
            pseudo_df = pd.read_csv(
                pseudo_path,
                usecols=['userId', 'pseudo_item_ids'],
                dtype={'userId': str, 'pseudo_item_ids': str},
            ).dropna(subset=['userId', 'pseudo_item_ids'])

            raw_user_lookup = {str(value).strip(): value for value in user_id['uid']}
            raw_item_lookup = {str(value).strip(): value for value in item_id['mid']}
            real_counts = rating.groupby('uid').size().to_dict()
            small_raw_users = {
                str(raw_user).strip()
                for raw_user, count in real_counts.items()
                if count < config['split_point']
            }
            known_pairs = {
                (str(row.uid).strip(), str(row.mid).strip())
                for row in rating[['uid', 'mid']].itertuples(index=False)
            }

            pseudo_rows = []
            skipped_large_users = 0
            skipped_unknown = 0
            skipped_duplicates = 0
            for row in pseudo_df.itertuples(index=False):
                raw_user_key = str(row.userId).strip()
                if raw_user_key not in raw_user_lookup:
                    skipped_unknown += 1
                    continue
                if raw_user_key not in small_raw_users:
                    skipped_large_users += 1
                    continue

                pseudo_item_ids = json.loads(row.pseudo_item_ids)
                if not isinstance(pseudo_item_ids, list):
                    raise ValueError(
                        f'pseudo_item_ids for user {raw_user_key} must be a JSON list.'
                    )
                for raw_item in pseudo_item_ids:
                    raw_item_key = str(raw_item).strip()
                    if raw_item_key not in raw_item_lookup:
                        skipped_unknown += 1
                        continue
                    pair = (raw_user_key, raw_item_key)
                    if pair in known_pairs:
                        skipped_duplicates += 1
                        continue
                    known_pairs.add(pair)
                    pseudo_rows.append({
                        'uid': raw_user_lookup[raw_user_key],
                        'mid': raw_item_lookup[raw_item_key],
                        'rating': 1.0,
                        'timestamp': 0,
                        'is_pseudo': 1,
                    })

            pseudo_rating = pd.DataFrame(
                pseudo_rows,
                columns=['uid', 'mid', 'rating', 'timestamp', 'is_pseudo'],
            )
            rating = pd.concat([rating, pseudo_rating], ignore_index=True)
            logging.info(
                'Loaded %d pseudo interactions for small clients; '
                'skipped %d large-user rows, %d unknown IDs, and %d duplicates.',
                len(pseudo_rating), skipped_large_users, skipped_unknown,
                skipped_duplicates,
            )
            print(f"Pseudo-interactions added to small clients: {len(pseudo_rating)}")

        rating = pd.merge(rating, user_id, on=['uid'], how='left')
        rating = pd.merge(rating, item_id, on=['mid'], how='left')
        if rating[['userId', 'itemId']].isna().any().any():
            raise ValueError('Pseudo data contains a user or item absent from real data.')
        user_dict = user_id.set_index('userId')['uid'].to_dict()
        item_dict = item_id.set_index('itemId')['mid'].to_dict()
    else:
        # The ali-ads IDs are already indexed.
        rating['userId'] = rating['uid']
        rating['itemId'] = rating['mid']
        user_dict = dict(zip(rating['userId'], rating['uid']))
        item_dict = dict(zip(rating['itemId'], rating['mid']))

    if config['dataset'] == 'douban' or config['dataset'] == 'bookcrossing':
        rating = rating[['userId', 'itemId', 'rating', 'is_pseudo']]
    else:
        rating = rating[['userId', 'itemId', 'rating', 'timestamp', 'is_pseudo']]
    logging.info('Range of userId is [{}, {}]'.format(rating.userId.min(), rating.userId.max()))
    logging.info('Range of itemId is [{}, {}]'.format(rating.itemId.min(), rating.itemId.max()))

    return rating, user_dict, item_dict

# Plot overall, large-client, and small-client results.
def plot_type1(lists,type,num,config):

    if num == 10:
        index = 0
    elif num == 20:
        index = 1

    test_recalls,small_proxy_test_recalls,big_test_recalls, proxy_test_recalls, small_test_recalls = lists
    plt.figure(figsize=(10, 5))
    test_recalls = [list[index] for list in test_recalls]
    small_proxy_test_recalls = [list[index] for list in small_proxy_test_recalls]
    big_test_recalls = [list[index] for list in big_test_recalls]
    proxy_test_recalls = [list[index] for list in proxy_test_recalls]
    small_test_recalls = [list[index] for list in small_test_recalls]
    plt.plot(range(1, len(test_recalls) + 1), test_recalls,label="Small and Big", color="blue", linestyle="solid", linewidth=1)
    plt.plot(range(1, len(small_proxy_test_recalls) + 1), small_proxy_test_recalls,label="Small and Proxy", color="#DABC60", linestyle="solid", linewidth=1)
    plt.plot(range(1, len(big_test_recalls) + 1), big_test_recalls,label="Big Clients", color="red", linestyle="dashed", linewidth=1)
    plt.plot(range(1, len(proxy_test_recalls) + 1), proxy_test_recalls,label="Proxy Model", color="purple", linestyle="dashed", linewidth=1)
    plt.plot(range(1, len(small_test_recalls) + 1), small_test_recalls,label="Small Clients", color="green", linestyle="dashdot", linewidth=1)
    plt.xlabel("Epoch")
    plt.ylabel(f"{type}@{num}")
    plt.title(f"ML-100K : {type}@{num}")

    step = math.floor(len(proxy_test_recalls)/20) if math.floor(len(proxy_test_recalls)/20) != 0 else 1

    plt.gca().xaxis.set_major_locator(MultipleLocator(step))
    plt.xlim(left=0)
    plt.ylim(bottom=0)

    plt.legend()
    plt.tight_layout()

    plot_path = f"{config['folder_path']}/{config['title']}-{type}@{num}.png"
    plt.savefig(plot_path)
    plt.show()

# Count interactions per client.
def calculate_interactions_clients(rating):
    user_interactions = rating.groupby('userId').size()
    user_interactions_dict = user_interactions.to_dict()
    return user_interactions_dict


def compute_metrics(evaluate_data, test_scores, negative_scores, Ks):
    test_users, test_items = evaluate_data[0].cpu().data.view(-1).tolist(), evaluate_data[1].cpu().data.view(-1).tolist()
    neg_users, neg_items = evaluate_data[2].cpu().data.view(-1).tolist(), evaluate_data[3].cpu().data.view(-1).tolist()
    tst_scores, neg_scores = test_scores.data.view(-1).tolist(), negative_scores.data.view(-1).tolist()
    # the golden set
    test = pd.DataFrame({'user': test_users,
                        'test_item': test_items,
                        'test_score': tst_scores})
    # the full set
    full = pd.DataFrame({'user': neg_users + test_users,
                        'item': neg_items + test_items,
                        'score': neg_scores + tst_scores})
    full = pd.merge(full, test, on=['user'], how='left')
    # rank the items according to the scores for each user
    full['rank'] = full.groupby('user')['score'].rank(method='first', ascending=False)
    full.sort_values(['user', 'rank'], inplace=True)
    recall, precision, ndcg = [], [], []
    for at_k in Ks:
        top_k = full[full['rank']<=at_k]
        test_in_top_k = top_k[top_k['test_item'] == top_k['item']].copy()  # golden items hit in the top_K items
        rec_k = len(test_in_top_k) * 1.0 / full['user'].nunique()
        # pre_k = len(test_in_top_k) * 1.0 / at_k
        test_in_top_k['ndcg'] = test_in_top_k['rank'].apply(lambda x: math.log(2) / math.log(1 + x)) # the rank starts from 1
        ndcg_k = test_in_top_k['ndcg'].sum() * 1.0 / full['user'].nunique()
        recall.append(rec_k)
        ndcg.append(ndcg_k)
        
    return recall, ndcg


def to_cpu_state(state_dict):
    """Clone a state-dict onto CPU so checkpoints are device independent."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in state_dict.items()
    }


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def save_log_result(config, test_recalls, test_ndcgs, final_test_round):
    current_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
    strr = current_time + '-' + 'Recall: ' + str(test_recalls[final_test_round]) + '-' \
        + '-' + 'NDCG: ' + str(test_ndcgs[final_test_round]) + '-' \
        + 'best_round: ' + str(final_test_round)
    sstrr = ''
    for k in config.keys():
        sstr = ', ' + f'{k}: ' + str(config[k])
        sstrr += sstr
    strr += sstrr
    file_name = "sh_result/"+config['dataset']+".txt"
    with open(file_name, 'a') as file:
        file.write(strr + '\n')

    # logging.info('fedcs')
    logging.info('recall_list: {}'.format(test_recalls))
    # logging.info('precision_list: {}'.format(test_precisions))
    logging.info('ndcg_list: {}'.format(test_ndcgs))

    logging.info('config: {}'.format(sstrr))
    logging.info('Best test recall: {}, ndcg: {} at round {}'.format(test_recalls[final_test_round],
                                                                                    # test_precisions[final_test_round],
                                                                                    test_ndcgs[final_test_round],
                                                                                    final_test_round))
    logging.info('\n')


def detect_param_change(current_config):
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
    parser.add_argument('--clients_sample_num', type=int, default=0)
    parser.add_argument('--num_round', type=int, default=2)
    parser.add_argument('--local_epoch', type=int, default=1)
    parser.add_argument('--lr_eta', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--lr_client', type=float, default=0.1)
    parser.add_argument('--dataset', type=str, default='ml-100k')
    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--big_latent_dim', type=int, default=128)
    parser.add_argument('--small_latent_dim', type=int, default=64)
    parser.add_argument('--num_negative', type=int, default=4) # number of negative samples for training
    parser.add_argument('--client_model_layers', type=str, default='128,32') # 2*emb_size, emb_size, 1
    parser.add_argument('--big_client_model_layers', type=str, default='256,64') # 2*emb_size, emb_size, 1
    parser.add_argument('--small_client_model_layers', type=str, default='128,32') # 2*emb_size, emb_size, 1
    parser.add_argument('--recall_k', type=str, default='10,20')
    parser.add_argument('--l2_regularization', type=float, default=0.)
    parser.add_argument('--use_cuda', type=boolean_string, default=False)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--NUM_NEG', type=int, default=999) # number of negative samples for val&tst
    parser.add_argument('--earlystop', type=int, default=10) # number of negative samples for val&tst
    parser.add_argument('--param_agg_type', type=str, default="weighted") # Parameter aggregation method.
    # The main configuration parser validates the new experiment parameters.
    args, _ = parser.parse_known_args()

    # Model.
    config = vars(args)
    if len(config['recall_k']) > 1:
        config['recall_k'] = [int(item) for item in config['recall_k'].split(',')]
    else:
        config['recall_k'] = [int(config['recall_k'])]

    if len(config['client_model_layers']) > 1:
        config['client_model_layers'] = [int(item) for item in config['client_model_layers'].split(',')]
        config['small_client_model_layers'] = [int(item) for item in config['small_client_model_layers'].split(',')]
        config['big_client_model_layers'] = [int(item) for item in config['big_client_model_layers'].split(',')]
    else:
        config['client_model_layers'] = int(config['client_model_layers'])
        config['small_client_model_layers'] = int(config['small_client_model_layers'])
        config['big_client_model_layers'] = int(config['big_client_model_layers'])

    if config['dataset'] == 'ml-1m':
        config['num_users'] = 6040
        config['num_items'] = 3706
        config['NUM_NEG'] = 99
        config['split_point'] = 315
    elif config['dataset'] == 'ml-100k':
        config['num_users'] = 943
        config['num_items'] = 1682
        config['NUM_NEG'] = 99
        config['split_point'] = 203
    elif config['dataset'] == 'baby':
        config['num_users'] = 5531
        config['num_items'] = 14328
        config['NUM_NEG'] = 99
        config['split_point'] = 13
    elif config['dataset'] == 'sjy-baby':
        config['num_users'] = 9723
        config['num_items'] = 6995
        config['NUM_NEG'] = 99
        config['split_point'] = 12
    elif config['dataset'] == 'beauty':
        config['num_users'] = 5237
        config['num_items'] = 27150
        config['NUM_NEG'] = 99
        config['split_point'] = 14
    elif config['dataset'] == 'toys_and_games':
        config['num_users'] = 5748
        config['num_items'] = 44791
        config['NUM_NEG'] = 99
        config['split_point'] = 20
    elif config['dataset'] == 'sports_and_outdoors':
        config['num_users'] = 5224
        config['num_items'] = 39877
        config['NUM_NEG'] = 99
        config['split_point'] = 20
    elif config['dataset'] == 'digital_music':
        config['num_users'] = 4575
        config['num_items'] = 31068
        config['NUM_NEG'] = 99
        config['split_point'] = 17
    elif config['dataset'] == 'movies_and_TV':
        config['num_users'] = 5565
        config['num_items'] = 32175
        config['NUM_NEG'] = 99
        config['split_point'] = 21
    elif config['dataset'] == 'electronics':
        config['num_users'] = 5081
        config['num_items'] = 26942
        config['NUM_NEG'] = 99
        config['split_point'] = 14
    elif config['dataset'] == 'clothing_Shoes_and_Jewelry':
        config['num_users'] = 4649
        config['num_items'] = 33731
        config['NUM_NEG'] = 99
        config['split_point'] = 13
    elif config['dataset'] == 'cDs_and_Vinyl':
        config['num_users'] = 3762
        config['num_items'] = 39892
        config['NUM_NEG'] = 99
        config['split_point'] = 24

    original_config = config

    for key,value in original_config.items():
        if value != current_config[key]:
            logging.info(f"current {key} is {current_config[key]},original is {original_config[key]}")


def readNPY(datasets, embedding_dimension):
    id_file_path = f"./data/{datasets}/user_semantic_embeddings_user_ids.npy"
    embedding_file_path = f"./data/{datasets}/user_semantic_embeddings.npy"
    embedding_path = Path(embedding_file_path)
    user_id_path = Path(id_file_path)

    embeddings = np.load(
        embedding_path,
        allow_pickle=False,
    )
    user_ids = np.load(
        user_id_path,
        allow_pickle=False,
    ).astype(str)

    if user_ids.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional user_ids array, got shape {user_ids.shape}"
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional embedding matrix, "
            f"got shape {embeddings.shape}"
        )

    expected_shape = (
        len(user_ids),
        embedding_dimension,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            "User IDs and embeddings do not match: "
            f"{len(user_ids)} user IDs, "
            f"embedding shape {embeddings.shape}, "
            f"expected {expected_shape}"
        )

    if len(np.unique(user_ids)) != len(user_ids):
        raise ValueError("Duplicate user IDs in user_ids.npy.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity.")

    result = {
        str(user_id): embeddings[index].astype(
            np.float32,
            copy=False,
        )
        for index, user_id in enumerate(user_ids)
    }

    return result
