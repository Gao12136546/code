import torch
from adapter import DistributionFeatureAdapter
import torch.nn.functional as F

class SmallClient(torch.nn.Module):
    def __init__(self, config):
        super(SmallClient, self).__init__()

        config['client_model_layers'] = config[f'small_client_model_layers']
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config[f'small_latent_dim']
        self.semantic_high_dim = config['semantic_high_dim']  # Original semantic embedding dimension.
        self.semantic_low_dim = config['small_latent_dim']  # Match the projected semantic dimension to the collaborative embedding.

        self.embedding_user = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        self.semantic_embedding = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.semantic_high_dim)
        self.semantic_embedding.weight.requires_grad = False

        self.semantic_encoder = torch.nn.Sequential(
            torch.nn.Linear(self.semantic_high_dim, self.semantic_low_dim),
            torch.nn.LeakyReLU(),
            torch.nn.LayerNorm(self.semantic_low_dim),
        )

        self.gate_network = torch.nn.Sequential(
            torch.nn.Linear(self.latent_dim + self.semantic_low_dim, self.latent_dim), torch.nn.Sigmoid())
        self.semantic_decoder = torch.nn.Sequential(torch.nn.Linear(self.semantic_low_dim, self.semantic_high_dim))


        self.fc_layers = torch.nn.ModuleList()
        for idx, (in_size, out_size) in enumerate(zip(config['client_model_layers'][:-1], config['client_model_layers'][1:])):
            self.fc_layers.append(torch.nn.Linear(in_size, out_size))

        self.affine_output = torch.nn.Linear(in_features=config['client_model_layers'][-1], out_features=1)
        self.logistic = torch.nn.Sigmoid()





    def forward(self, item_indices, is_proxy = False, return_logits = False, return_recon = False,use_semantic = True):
        if self.config['use_cuda']:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)).cuda())
        else:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)))

        reconstructed_semantic = None

        if use_semantic:
            if self.config['use_cuda']:
                user_sem_emb = self.semantic_embedding(torch.tensor([0] * len(item_indices)).cuda())
            else:
                user_sem_emb = self.semantic_embedding(torch.tensor([0] * len(item_indices)))

            # Compute the fused user embedding.
            semantic_latent = self.semantic_encoder(user_sem_emb)
            fusion_input = torch.cat([user_embedding, semantic_latent], dim=-1)
            gate = self.gate_network(fusion_input)
            user_embedding = (gate * user_embedding + (1 - gate) * semantic_latent)
            reconstructed_semantic = F.normalize(
                self.semantic_decoder(semantic_latent),
                p=2,
                dim=1
            )

        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)

        for layer in self.fc_layers:
            vector = layer(vector)
            vector = torch.nn.LeakyReLU()(vector)

        logits = self.affine_output(vector)
        rating = self.logistic(logits)



        result = (rating,)

        if is_proxy:
            result += (vector,)

        if return_logits:
            result += (logits,)

        if return_recon:
            result += (reconstructed_semantic,)

        return rating if len(result) == 1 else result


    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass



class ProxyModel(torch.nn.Module):
    def __init__(self, config):
        super(ProxyModel, self).__init__()

        config['client_model_layers'] = config[f'small_client_model_layers']
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config[f'small_latent_dim']

        self.embedding_user = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        self.fc_layers = torch.nn.ModuleList()
        for idx, (in_size, out_size) in enumerate(zip(config['client_model_layers'][:-1], config['client_model_layers'][1:])):
            self.fc_layers.append(torch.nn.Linear(in_size, out_size))

        self.affine_output = torch.nn.Linear(in_features=config['client_model_layers'][-1], out_features=1)
        self.logistic = torch.nn.Sigmoid()



    def forward(self, item_indices, is_proxy = False, return_logits = False, return_recon = False):
        if self.config['use_cuda']:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)).cuda())
        else:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)))


        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)

        for layer in self.fc_layers:
            vector = layer(vector)
            vector = torch.nn.LeakyReLU()(vector)

        logits = self.affine_output(vector)
        rating = self.logistic(logits)



        result = (rating,)

        if is_proxy:
            result += (vector,)

        if return_logits:
            result += (logits,)

        return rating if len(result) == 1 else result


    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass




class BigClient(torch.nn.Module):
    def __init__(self, config):
        super(BigClient, self).__init__()
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config['big_latent_dim']

        self.embedding_user = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        self.fc_layers = torch.nn.ModuleList()
        for idx, (in_size, out_size) in enumerate(zip(config['big_client_model_layers'][:-1], config['big_client_model_layers'][1:])):
            self.fc_layers.append(torch.nn.Linear(in_size, out_size))

        self.affine_output = torch.nn.Linear(in_features=config['big_client_model_layers'][-1], out_features=1)
        self.logistic = torch.nn.Sigmoid()

        # Final feature dimension of the small model.
        small_feature_dim = config['small_client_model_layers'][-1]

        # Final feature dimension of the large model.
        big_feature_dim = config['big_client_model_layers'][-1]

        # Align the feature distributions.
        self.distribution_adapter = DistributionFeatureAdapter(
            original_dim= big_feature_dim,
            aim_dim= small_feature_dim,
            hidden_dim=config['distribution_adapter_hidden_dim']
        )

    def forward(self, item_indices, return_feature = False, return_logits = False):
        if self.config['use_cuda']:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)).cuda())
        else:
            user_embedding = self.embedding_user(torch.tensor([0] * len(item_indices)))
        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)
        for idx, _ in enumerate(range(len(self.fc_layers))):
            vector = self.fc_layers[idx](vector)
            vector = torch.nn.LeakyReLU()(vector)

        # Intermediate features.
        hidden_feature = vector

        logits = self.affine_output(vector)
        rating = self.logistic(logits)

        result = (rating,)

        if return_feature:
            distribution_feature = self.distribution_adapter(hidden_feature)
            result += (distribution_feature,)

        if return_logits:
            result += (logits,)

        return rating if len(result) == 1 else result

    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass






