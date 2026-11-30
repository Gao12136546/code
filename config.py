import argparse

def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'

def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
    parser.add_argument('--clients_sample_num', type=int, default=0)
    parser.add_argument('--num_round', type=int, default=300)
    parser.add_argument('--local_epoch', type=int, default=1)
    parser.add_argument('--big_local_epoch', type=int, default=1)
    parser.add_argument('--lr_eta', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--lr_client', type=float, default=0.1)
    parser.add_argument('--big_lr_client', type=float, default=0.1)
    parser.add_argument('--dataset', type=str, default='baby')
    parser.add_argument('--latent_dim', type=int, default=8)
    parser.add_argument('--big_latent_dim', type=int, default=64)
    parser.add_argument('--small_latent_dim', type=int, default=8)
    parser.add_argument('--num_negative', type=int, default=4) # number of negative samples for training
    parser.add_argument('--client_model_layers', type=str, default='16, 8') # 2*emb_size, emb_size, 1
    parser.add_argument('--big_client_model_layers', type=str, default='128, 64, 32, 16') # 2*emb_size, emb_size, 1
    parser.add_argument('--small_client_model_layers', type=str, default='16, 8') # 2*emb_size, emb_size, 1
    parser.add_argument('--distribution_adapter_hidden_dim', type=int, default=24) # 2*emb_size, emb_size, 1
    parser.add_argument('--recall_k', type=str, default='10,20')
    parser.add_argument('--l2_regularization', type=float, default=0.)
    parser.add_argument('--big_to_proxy_weight', type=float, default=0.01)
    parser.add_argument('--distribution_kd_weight', type=float, default=0)
    parser.add_argument('--proxy_to_big_weight', type=float, default=1)
    parser.add_argument('--proxy_to_big_temp', type=float, default=3)
    parser.add_argument('--full_catalog_batch_size', type=int, default=1024,
                        help='Forward chunk size for once-per-round full-catalog KD; Softmax is global.')
    parser.add_argument('--big_to_proxy_temp', type=float, default=1)
    parser.add_argument('--use_cuda', type=boolean_string, default=False)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--NUM_NEG', type=int, default=999) # number of negative samples for val&tst
    parser.add_argument('--earlystop', type=int, default=300) # number of negative samples for val&tst
    parser.add_argument('--param_agg_type', type=str, default="weighted") # Parameter aggregation method.
    parser.add_argument('--semantic_high_dim', type=int, default=384) # Text encoder output dimension.
    parser.add_argument('--pseudo_phrase', type=boolean_string, default=False,
                        help='Whether to add pseudo interactions to small clients.')
    parser.add_argument('--pseudo_file', type=str, default="",
                        help='CSV containing raw userId and pseudo_item_ids.')
    parser.add_argument('--pseudo_loss_weight', type=float, default=1.0,
                        help='Weight of the pseudo-interaction recommendation loss.')
    parser.add_argument('--semantic_recon_weight', type=float, default=1.0,
                        help='Weight of the semantic reconstruction loss.')
    parser.add_argument('--checkpoint_path', type=str, default='',
                        help='Checkpoint loaded before round 0; empty starts from scratch.')
    parser.add_argument('--save_checkpoint_path', type=str, default='',
                        help='Best-checkpoint output path; empty uses log/<dataset>_best_param.pt.')
    args = parser.parse_args()

    # Model.
    config = vars(args)
    if config['full_catalog_batch_size'] <= 0:
        raise ValueError('full_catalog_batch_size must be positive.')
    if config['proxy_to_big_temp'] <= 0:
        raise ValueError('proxy_to_big_temp must be positive.')
    if config['pseudo_loss_weight'] < 0.0:
        raise ValueError('pseudo_loss_weight must be non-negative.')
    if config['semantic_recon_weight'] < 0.0:
        raise ValueError('semantic_recon_weight must be non-negative.')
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

    if config['dataset'] == 'steam':
        config['num_users'] = 3757
        config['num_items'] = 5113
        config['NUM_NEG'] = 999
        config['split_point'] = 60
    elif config['dataset'] == 'baby':
        config['num_users'] = 5531
        config['num_items'] = 14328
        config['NUM_NEG'] = 999
        config['split_point'] = 13
    elif config['dataset'] == 'yelp':
        config['num_users'] = 4676
        config['num_items'] = 37484
        config['NUM_NEG'] = 999
        config['split_point'] = 46
    elif config['dataset'] == 'citeulike-a':
        config['num_users'] = 3097
        config['num_items'] = 16792
        config['NUM_NEG'] = 999
        config['split_point'] = 89


    return config

if __name__ == '__main__':
    config = get_config()
    print(f'./saved_model/{config["save_name"]}')
