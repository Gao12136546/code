from typing import Any, Union

import os
import torch.optim
from tqdm import tqdm
from fedncf import BigClient, SmallClient, ProxyModel
from utils import *
import numpy as np
import copy
from data import UserItemRatingDataset
from torch.utils.data import DataLoader
import torch.nn.functional as F

class Trainer(object):
    """Meta Trainer for training & evaluating NCF model

    Note: Subclass should implement self.client_model and self.server_model!
    """

    def __init__(self, config):
        self.config = config  # model configuration
        self.server_model_param = {}
        self.server_big_model_param = {} # Server-side aggregate for large clients.
        self.client_model_params = {}  # Local client parameters.
        self.proxy_model_params = {}  # Local proxy parameters.
        self.user_id_mapping = None
        self.item_id_mapping = None
        self.big_client_optimizers = {}  # Optimizers for large clients.
        self.big_client_list = []  # Large clients participating in aggregation.
        self.small_client_list = []  # Small clients.
        self.tmp_server_big_model_param = {} # Temporary aggregate for large clients.
        self.tmp_server_model_param = {}
        self.tmp_server_small_model_param = {} # Temporary aggregate for small clients.
        self.tmp_server_proxy_model_param = {} # Temporary aggregate for proxies.
        self.client_crit = torch.nn.BCELoss()
        self.client_crit_per_sample = torch.nn.BCELoss(reduction='none')
        self.dis_crit = torch.nn.MSELoss()
        self.tmp_server_small_model_weight = {}
        self.checkpoint_loaded = False

    def instance_user_train_loader(self, user_train_data):
        """instance a user's train loader."""
        dataset = UserItemRatingDataset(user_tensor=torch.LongTensor(user_train_data[0]),
                                        item_tensor=torch.LongTensor(user_train_data[1]),
                                        target_tensor=torch.FloatTensor(user_train_data[2]),
                                        pseudo_mask_tensor=torch.FloatTensor(user_train_data[3]))
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)

    def is_optimizer_bound_to_model(self,optimizer, optimizer_u, optimizer_i, model):
        optimizer_param_ids = set()
        for group in optimizer.param_groups:
            for p in group['params']:
                optimizer_param_ids.add(id(p))

        for group in optimizer_u.param_groups:
            for p in group['params']:
                optimizer_param_ids.add(id(p))

        for group in optimizer_i.param_groups:
            for p in group['params']:
                optimizer_param_ids.add(id(p))

        model_param_ids = set(id(p) for p in model.parameters())

        return optimizer_param_ids == model_param_ids

    def fed_train_big_single_batch(self, model_client, batch_data, local_optimizers, proxy_model):
        """train a batch and return an updated model."""
        _, items, ratings, pseudo_mask = batch_data
        ratings = ratings.float()
        if (pseudo_mask > 0.5).any():
            raise ValueError('Pseudo interactions must not be assigned to a big client.')
        model_client.train()

        if self.config['use_cuda'] is True:
            items, ratings = items.cuda(), ratings.cuda()

        # Train the local model.
        optimizer, optimizer_u, optimizer_i = local_optimizers
        optimizer.zero_grad()
        optimizer_u.zero_grad()
        optimizer_i.zero_grad()

        ratings_pred, distribution_feature, logits = model_client(items, True, True)
        ratings_pred = ratings_pred.view(-1)
        local_loss = self.client_crit(ratings_pred, ratings)

        # Compute the mean and variance of the large model's features.
        big_mu, big_var = compute_distribution_feature(distribution_feature)

        # Keep the proxy teacher fixed.
        proxy_model.eval()

        with torch.no_grad():
            proxy_ratings_pred, proxy_distribution_feature, proxy_logits = proxy_model(items, True, True)
            proxy_mu, proxy_var = compute_distribution_feature(proxy_distribution_feature)

        # Feature distribution loss.
        mean_distillation_loss = F.mse_loss(proxy_mu, big_mu)
        var_distillation_loss = F.mse_loss(torch.log(proxy_var), torch.log(big_var))
        distribution_distillation_loss = mean_distillation_loss + var_distillation_loss
        distribution_distillation_loss = distribution_distillation_loss * self.config["distribution_kd_weight"]

        # Compute BCE and feature loss per batch, then run prediction distillation after local training.
        loss = local_loss + distribution_distillation_loss


        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_client.parameters(), 5)
        optimizer.step()
        optimizer_u.step()
        optimizer_i.step()


        return model_client, proxy_model, loss.item(), 0.0, distribution_distillation_loss.item()

    def fed_train_big_full_catalog_kd(self, model_client, local_optimizers, proxy_teacher):
        """Run full-catalog KL once per participating large client using the proxy frozen at the start of the round."""
        weight = self.config['proxy_to_big_weight']
        if weight == 0:
            return 0.0

        model_client.train()
        proxy_teacher.eval()
        for optimizer in local_optimizers:
            optimizer.zero_grad()

        device = model_client.embedding_item.weight.device
        chunk_size = self.config['full_catalog_batch_size']
        student_logits, teacher_logits = [], []
        # Score every item ID once, without reading test labels or assigning negative labels.
        for start in range(0, self.config['num_items'], chunk_size):
            items = torch.arange(start, min(start + chunk_size, self.config['num_items']), device=device)
            _, logits = model_client(items, False, True)
            student_logits.append(logits)
            with torch.no_grad():
                _, logits = proxy_teacher(items, False, True)
                teacher_logits.append(logits)

        # Concatenate logits before applying a single softmax across the full catalog.
        # Keep each student chunk's computation graph for one backward pass and optimizer update.
        kd_loss = weight * listwise_softmax_kd_loss(
            student_logits=torch.cat(student_logits, dim=0),
            teacher_logits=torch.cat(teacher_logits, dim=0),
            T=self.config['proxy_to_big_temp'],
        )
        kd_loss.backward()
        torch.nn.utils.clip_grad_norm_(model_client.parameters(), 5)
        for optimizer in local_optimizers:
            optimizer.step()
        return kd_loss.item()


    def pack_big_client_test_neg_item(self,test_data):
        negative_items = test_data[3]
        big_client_test_neg_item = {}
        for user in self.big_client_list:
            negative_item = negative_items[user * self.config['NUM_NEG']: (user + 1) * self.config['NUM_NEG']]
            big_client_test_neg_item[self.user_id_mapping[user]] = negative_item

        return big_client_test_neg_item


    def _pseudo_predictions(self, model_client, items, use_semantic):
        """Build a pseudo graph for private user and semantic-fusion modules only."""
        trainable_prefixes = {'embedding_user'}
        if use_semantic:
            trainable_prefixes.update({'semantic_encoder', 'gate_network'})

        frozen_parameters = []
        for name, parameter in model_client.named_parameters():
            prefix = name.split('.')[0]
            if prefix not in trainable_prefixes and parameter.requires_grad:
                frozen_parameters.append(parameter)
                parameter.requires_grad_(False)

        try:
            return model_client(items, use_semantic=use_semantic).view(-1)
        finally:
            for parameter in frozen_parameters:
                parameter.requires_grad_(True)

    def fed_train_small_single_batch(self,model_client, batch_data,local_optimizers, use_semantic=True):
        """Train real and pseudo blocks with separate gradient scopes.

        Real interactions update the normal small-client model. Pseudo blocks
        update embedding_user plus semantic_encoder/gate_network when semantic
        input exists. Item embeddings and the recommendation MLP are excluded
        from the pseudo graph. The decoder is trained only by reconstruction.
        """
        _, items, ratings, pseudo_mask = batch_data
        ratings = ratings.float()
        pseudo_mask = pseudo_mask.float()
        model_client.train()

        if self.config['use_cuda'] is True:
            items, ratings, pseudo_mask = items.cuda(), ratings.cuda(), pseudo_mask.cuda()

        # Train the local model.
        optimizer, optimizer_u, optimizer_i = local_optimizers

        optimizer.zero_grad()
        optimizer_u.zero_grad()
        optimizer_i.zero_grad()

        # pseudo_rows = pseudo_mask > 0.5
        # real_rows = ~pseudo_rows
        # real_loss_sum = ratings.new_zeros(())
        # pseudo_loss_sum = ratings.new_zeros(())
        #
        # if real_rows.any():
        #     real_predictions = model_client(
        #         items[real_rows],
        #         use_semantic=use_semantic
        #     ).view(-1)
        #
        #     real_loss_sum = self.client_crit_per_sample(
        #         real_predictions,
        #         ratings[real_rows]
        #     ).sum()
        #
        # if pseudo_rows.any() and self.config['pseudo_loss_weight'] > 0.0:
        #     pseudo_predictions = self._pseudo_predictions(
        #         model_client,
        #         items[pseudo_rows],
        #         use_semantic
        #     )
        #
        #     pseudo_loss_sum = self.client_crit_per_sample(
        #         pseudo_predictions,
        #         ratings[pseudo_rows]
        #     ).sum()
        #
        # total_count = ratings.numel()
        #
        # local_loss = (
        #                      real_loss_sum
        #                      + self.config['pseudo_loss_weight'] * pseudo_loss_sum
        #              ) / max(total_count, 1)

        pseudo_rows = pseudo_mask > 0.5
        real_rows = ~pseudo_rows
        real_loss = ratings.new_zeros(())
        pseudo_loss = ratings.new_zeros(())

        if real_rows.any():
            real_predictions = model_client(
                items[real_rows], use_semantic=use_semantic
            ).view(-1)
            real_loss = self.client_crit_per_sample(
                real_predictions, ratings[real_rows]
            ).mean()

        if pseudo_rows.any() and self.config['pseudo_loss_weight'] > 0.0:
            pseudo_predictions = self._pseudo_predictions(
                model_client, items[pseudo_rows], use_semantic
            )
            pseudo_loss = self.client_crit_per_sample(
                pseudo_predictions, ratings[pseudo_rows]
            ).mean()

        local_loss = (
                real_loss + self.config['pseudo_loss_weight'] * pseudo_loss
        )

        # Only clients with semantic embeddings incur a reconstruction loss.
        if use_semantic:
            semantic_latent = model_client.semantic_encoder(
                model_client.semantic_embedding.weight
            )
            reconstructed_semantic = F.normalize(
                model_client.semantic_decoder(semantic_latent), p=2, dim=1
            )
            loss_recon_semantic = (
                    1 -
                    F.cosine_similarity(
                        reconstructed_semantic,
                        model_client.semantic_embedding.weight,
                        dim=1
                    ).mean()
            )

            loss = (
                local_loss
                + self.config['semantic_recon_weight'] * loss_recon_semantic
            )
        else:
            loss_recon_semantic = None
            loss = local_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_client.parameters(), 5)
        optimizer.step()
        optimizer_u.step()
        optimizer_i.step()

        return model_client, loss.item(), 0 if loss_recon_semantic is None else loss_recon_semantic.item()

    def has_semantic_embedding(self, user):
        """Check whether a small client has an external semantic embedding."""
        user_name = str(self.user_id_mapping[user])
        return user_name in self.semantic_emb and self.semantic_emb[user_name] is not None

    def fed_train_proxy_single_batch(self, model_client, proxy_model, batch_data, proxy_optimizers):
        """train a batch and return an updated model."""
        # Prepare the training batch.
        _, items, ratings, pseudo_mask = batch_data
        ratings = ratings.float()
        if (pseudo_mask > 0.5).any():
            raise ValueError('Pseudo interactions must not be used to train a proxy model.')
        if self.config['use_cuda'] is True:
            items, ratings = items.cuda(), ratings.cuda()

        proxy_model.train()
        model_client.eval()

        # Unpack the optimizers.
        optimizer, optimizer_u, optimizer_i = proxy_optimizers
        optimizer.zero_grad()
        optimizer_u.zero_grad()
        optimizer_i.zero_grad()

        # Get the large model's predictions.
        with torch.no_grad():
            big_ratings_pred,big_logits  = model_client(items, False, True)

        # Get proxy predictions and logits.
        proxy_ratings_pred, proxy_logits = proxy_model(items, False, True, False)

        # Recommendation loss.
        proxy_loss = self.client_crit(proxy_ratings_pred.view(-1), ratings)
        # Logit distillation loss.
        # logits_distillation_loss = binary_logits_kd_loss(
        #     student_logits=proxy_logits,
        #     teacher_logits=big_logits,
        #     T=self.config["big_to_proxy_temp"]
        # )

        logits_distillation_loss = listwise_softmax_kd_loss(
                student_logits=proxy_logits,
                teacher_logits=big_logits,
                T=self.config["big_to_proxy_temp"]
        )

        logits_distillation_loss = logits_distillation_loss * self.config["big_to_proxy_weight"]

        # Backpropagate the combined loss.
        loss = proxy_loss + logits_distillation_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proxy_model.parameters(), 5)
        optimizer.step()
        optimizer_u.step()
        optimizer_i.step()

        return proxy_model, loss.item(), logits_distillation_loss.item()

    def aggregate_big_clients_params_peruser(self, client_param, num_part, t, user):
        """receive client models' parameters in a round, aggregate them and store the aggregated result for server."""
        if user in self.big_client_list:
            if self.tmp_server_big_model_param == {}:
                for key in self.big_server_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_big_model_param[key] = user_params * self.big_clients_weight[user]
            else:
                for key in self.big_server_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_big_model_param[key].data += user_params * self.big_clients_weight[user]

        if t == num_part - 1:
            self.server_big_model_param = {}
            # Finalize the server parameters after the last client.
            for key in self.big_server_keys:
                self.server_big_model_param[key] = self.tmp_server_big_model_param[key].data
            self.tmp_server_big_model_param = {}



    # Weighted aggregation.
    def aggregate_clients_params_weighted(self, client_param, num_part, t, user, use_semantic=True):
        if t == 0:
            # self.server_model_param = copy.deepcopy(client_param)
            for key in self.small_server_keys:
                user_params = copy.deepcopy(client_param[key].data).cpu()
                self.tmp_server_model_param[key] = user_params * self.clients_weight[user]

            if user in self.small_client_list and use_semantic:
                for key in self.llm_module_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_model_param[key] = user_params * self.small_clients_weight[user]
                    self.tmp_server_small_model_weight[key] = self.small_clients_weight[user]
            else:
                for key in self.llm_module_keys:
                    self.tmp_server_model_param[key] = 0
                    self.tmp_server_small_model_weight[key] = 0
        else:
            # print(self.server_model_param)
            for key in self.small_server_keys:
                user_params = copy.deepcopy(client_param[key].data).cpu()
                self.tmp_server_model_param[key].data += user_params * self.clients_weight[user]

            if user in self.small_client_list and use_semantic:
                for key in self.llm_module_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_model_param[key] += user_params * self.small_clients_weight[user]
                    self.tmp_server_small_model_weight[key] += self.small_clients_weight[user]

        if t == num_part - 1:
            self.server_model_param = {}
            # Finalize the server parameters after the last client.
            for key in self.small_server_keys:
                self.server_model_param[key] = self.tmp_server_model_param[key].data

            for key in self.llm_module_keys:
                self.server_model_param[key] = self.tmp_server_model_param[key].data / self.tmp_server_small_model_weight[key]

            self.tmp_server_model_param = {}
            self.tmp_server_small_model_weight = {}


    def aggregate_proxy_clients_params_peruser(self, client_param, num_part, t, user):
        """receive client models' parameters in a round, aggregate them and store the aggregated result for server."""
        if user in self.big_client_list:
            if self.tmp_server_proxy_model_param == {}:
                for key in self.server_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_proxy_model_param[key] = user_params
            else:
                for key in self.server_keys:
                    user_params = copy.deepcopy(client_param[key].data).cpu()
                    self.tmp_server_proxy_model_param[key].data += user_params
                    if torch.isnan(self.tmp_server_model_param[key]).any():
                        print("NaN detected")

        if t == num_part - 1:
            self.server_proxy_model_param = {}
            # Finalize the server parameters after the last client.
            for key in self.server_keys:
                self.server_proxy_model_param[key] = self.tmp_server_proxy_model_param[key].data / len(self.big_client_list)
            self.tmp_server_proxy_model_param = {}

    def get_big_optimizer(self,model):
        if isinstance(model,BigClient):
            lr_client = self.config['big_lr_client']
        else:
            lr_client = self.config['lr_client']

        iemb_lr = lr_client* self.config['num_items'] * self.config['lr_eta'] - lr_client
        uemb_lr = lr_client / self.config['clients_sample_ratio'] * self.config['lr_eta'] - lr_client

        if isinstance(model,BigClient):
            optimizer = torch.optim.SGD(
                [{"params": model.fc_layers.parameters()},
                 {"params": model.affine_output.parameters()},
                 {"params": model.distribution_adapter.parameters()}],
                lr=lr_client)  # MLP optimizer
        else:
            optimizer = torch.optim.SGD(
                [{"params": model.fc_layers.parameters()},
                 {"params": model.affine_output.parameters()}],
                lr=lr_client)  # MLP optimizer

        optimizer_u = torch.optim.SGD(model.embedding_user.parameters(),
                                      lr=uemb_lr)  # User optimizer
        # optimizer_i is responsible for updating item embedding.
        optimizer_i = torch.optim.SGD(model.embedding_item.parameters(),
                                      lr=iemb_lr)  # Item optimizer

        optimizers = [optimizer, optimizer_u, optimizer_i]

        return optimizers

    def get_small_optimizer(self,model,use_semantic=True):
        iemb_lr = self.config['lr_client'] * self.config['num_items'] * self.config['lr_eta'] - self.config['lr_client']
        uemb_lr = self.config['lr_client'] / self.config['clients_sample_ratio'] * self.config['lr_eta'] - self.config[
            'lr_client']

        param_groups = [
            {"params": model.fc_layers.parameters()},
            {"params": model.affine_output.parameters()},
        ]
        if use_semantic:
            param_groups.extend([
                {"params": model.semantic_decoder.parameters()},
                {"params": model.semantic_encoder.parameters()},
                {"params": model.gate_network.parameters()},
            ])
        optimizer = torch.optim.SGD(param_groups, lr=self.config['lr_client'])  # MLP optimizer

        optimizer_u = torch.optim.SGD(model.embedding_user.parameters(),
                                      lr=uemb_lr)  # User optimizer
        # optimizer_i is responsible for updating item embedding.
        optimizer_i = torch.optim.SGD(model.embedding_item.parameters(),
                                      lr=iemb_lr)  # Item optimizer

        optimizers = [optimizer, optimizer_u, optimizer_i]

        return optimizers


    def fed_train_a_round(self, all_train_data, round_id):
        # Sample clients for this round.
        if self.config['clients_sample_ratio'] <= 1:
            num_participants = int(self.config['num_users'] * self.config['clients_sample_ratio'])
            participants = np.random.choice(self.config['num_users'], num_participants,replace=False)  # from 0 to num_users-1
        else:
            participants = np.random.choice(self.config['num_users'], self.config['clients_sample_num'], replace=False)

        all_loss = 0
        all_loss_recon_semantic = 0
        proxy_loss = 0
        big_loss = 0
        big_to_proxy_dis_loss = 0
        proxy_to_big_dis_loss = 0
        distribution_distillation_loss = 0
        for uidx, user in tqdm(enumerate(participants), total=len(participants), desc=f"Round {round_id}"):

            model_client = copy.deepcopy(self.getClientModel(user))
            if user in self.big_client_list:
                proxy_model = copy.deepcopy(self.proxy_model)
            else:
                proxy_model = None

            # Load client parameters.
            if round_id != 0 or self.checkpoint_loaded:
                user_param_dict = self.load_local_param(user=user)
                model_client.load_state_dict(user_param_dict)
                # Load the corresponding proxy for each large client.
                if user in self.big_client_list:
                    proxy_user_param_dict = self.proxy_load_local_param(user, proxy_model)
                    proxy_model.load_state_dict(proxy_user_param_dict)
            else:
                if user in self.small_client_list:
                    # Load the small client's semantic embedding.
                    user_param_dict = copy.deepcopy(model_client.state_dict())
                    user_param_dict = self._load_user_semantic_embedding(user, user_param_dict)
                    model_client.load_state_dict(user_param_dict)


            # Set up the optimizers.
            if user in self.small_client_list:
                use_semantic = self.has_semantic_embedding(user)
                local_optimizers = self.get_small_optimizer(model_client, use_semantic=use_semantic) # Small client.
            else:
                use_semantic = False
                local_optimizers = self.get_big_optimizer(model_client) # Large client.
                proxy_optimizers = self.get_big_optimizer(proxy_model) # Proxy model.


            # Local training.
            user_train_data = [
                all_train_data[0][user],
                all_train_data[1][user],
                all_train_data[2][user],
                all_train_data[3][user],
            ]
            user_dataloader = self.instance_user_train_loader(user_train_data)
            model_client.train()
            if user in self.big_client_list:
                proxy_model.train()

            # Initialize epoch losses.
            epoch_loss = 0
            epoch_proxy_loss = 0
            epoch_big_loss = 0
            epoch_recon_semantic = 0
            epoch_big_to_proxy_dis_loss = 0
            epoch_proxy_to_big_dis_loss = 0
            epoch_distribution_distillation_loss = 0
            # Initialize sample counters.
            sample_num = 0
            small_sample_num = 0

            local_epoch = self.config['local_epoch']
            if user in self.big_client_list:
                proxy_train = False
                local_epoch = self.config['big_local_epoch']
                tmp_proxy_model = copy.deepcopy(proxy_model)
                tmp_proxy_model.eval()
                tmp_proxy_model.requires_grad_(False)

            for epoch in range(local_epoch):
                for batch_id, batch in enumerate(user_dataloader):
                    assert isinstance(batch[0], torch.LongTensor)
                    # Train the large model locally before the full-catalog distillation step.
                    if user in self.big_client_list:
                        model_client, tmp_proxy_model, loss_batch, proxy_to_big_dis_loss_batch,distribution_distillation_loss_batch  = self.fed_train_big_single_batch(
                            model_client,
                            batch,
                            local_optimizers,
                            tmp_proxy_model
                        )
                    else:
                        # Train the small model locally.
                        model_client, loss_batch, loss_recon_semantic_batch = self.fed_train_small_single_batch(
                            model_client,
                            batch,
                            local_optimizers,
                            use_semantic
                        )

                        if use_semantic:
                            epoch_recon_semantic += loss_recon_semantic_batch * len(batch[0])
                            small_sample_num += len(batch[0])

                    # Accumulate the epoch loss.
                    epoch_loss += loss_batch * len(batch[0])
                    sample_num += len(batch[0])

                    # Train the proxy.
                    if user in self.big_client_list:
                        if not proxy_train:
                            proxy_model, proxy_loss_batch, big_to_proxy_dis_loss_batch = self.fed_train_proxy_single_batch(
                                model_client, proxy_model, batch, proxy_optimizers)
                            epoch_proxy_loss += proxy_loss_batch * len(batch[0])
                            epoch_big_to_proxy_dis_loss += big_to_proxy_dis_loss_batch * len(batch[0])


                        epoch_big_loss += loss_batch * len(batch[0])
                        epoch_proxy_to_big_dis_loss += proxy_to_big_dis_loss_batch * len(batch[0])
                        epoch_distribution_distillation_loss += distribution_distillation_loss_batch * len(batch[0])

                proxy_train = True

            # Apply full-catalog distillation once per participating large client per round.
            full_catalog_kd_loss = 0.0
            if user in self.big_client_list:
                full_catalog_kd_loss = self.fed_train_big_full_catalog_kd(
                    model_client, local_optimizers, tmp_proxy_model
                )

            # Compute client losses.
            loss = epoch_loss / sample_num + full_catalog_kd_loss
            all_loss += loss
            if user in self.big_client_list:
                user_big_loss = epoch_big_loss / sample_num + full_catalog_kd_loss
                user_proxy_loss = epoch_proxy_loss / (sample_num/local_epoch)
                user_big_to_proxy_dis_loss = epoch_big_to_proxy_dis_loss / (sample_num/local_epoch)
                # Keep the full-catalog term as one weighted KL per client.
                user_proxy_to_big_dis_loss = full_catalog_kd_loss
                user_distribution_distillation_loss = epoch_distribution_distillation_loss / sample_num

                big_loss += user_big_loss
                proxy_loss += user_proxy_loss
                big_to_proxy_dis_loss += user_big_to_proxy_dis_loss
                proxy_to_big_dis_loss += user_proxy_to_big_dis_loss
                distribution_distillation_loss += user_distribution_distillation_loss

            # Compute the small client's reconstruction loss.
            if user in self.small_client_list and use_semantic and small_sample_num > 0:
                loss_recon_semantic = epoch_recon_semantic / small_sample_num
                all_loss_recon_semantic += loss_recon_semantic


            # Store personalized model parameters.
            client_param = model_client.state_dict()
            self.client_model_params[user] = {}
            for key in self.client_keys:
                self.client_model_params[user][key] = copy.deepcopy(client_param[key].data).cpu()

            # Store personalized proxy and large-client adapter parameters.
            if user in self.big_client_list:
                proxy_param = proxy_model.state_dict()
                self.proxy_model_params[user] = {}
                for key in self.client_keys:
                    self.proxy_model_params[user][key] = copy.deepcopy(proxy_param[key].data).cpu()
                for key in self.adapter_keys:
                    self.client_model_params[user][key] = copy.deepcopy(client_param[key].data).cpu()
                for key in self.big_client_keys:
                    self.client_model_params[user][key] = copy.deepcopy(client_param[key].data).cpu()


            # Aggregate large clients.
            # self.aggregate_big_clients_params_peruser(client_param, len(participants), uidx, user)
            # Aggregate small clients and proxies.
            if user in self.big_client_list:
                self.aggregate_clients_params_weighted(proxy_param, len(participants), uidx, user,False)
            else:
                self.aggregate_clients_params_weighted(client_param, len(participants), uidx, user,use_semantic)
            # Small-client aggregation for evaluation.
            # self.aggregate_small_clients_params_weighted(client_param, len(participants), uidx, user)

        semantic_small_count = sum(
            1 for user in participants
            if user in self.small_client_list and self.has_semantic_embedding(user)
        )

        return (
                all_loss / len(participants),
                big_loss / len(self.big_client_list),
                proxy_loss / len(self.big_client_list),
                big_to_proxy_dis_loss / len(self.big_client_list),
                proxy_to_big_dis_loss / len(self.big_client_list),
                distribution_distillation_loss / len(self.big_client_list),
                all_loss_recon_semantic / max(semantic_small_count, 1)
                )

    def _load_user_semantic_embedding(self, user, user_param_dict):
        if not self.has_semantic_embedding(user):
            return user_param_dict

        user_name = str(self.user_id_mapping[user])
        user_sem_emb = self.semantic_emb[user_name]
        user_param_dict['semantic_embedding.weight'] = torch.tensor(
            user_sem_emb,
            dtype=torch.float32,
        ).unsqueeze(0)
        return user_param_dict

    def param_client_client(self, user, client_param, save=True):
        # parameter transfer within client model
        key = 'embedding_user.weight'
        # save=True: save param from client_param -> self.client_model_params
        if save:
            self.client_model_params[user] = {}
            self.client_model_params[user][key] = copy.deepcopy(client_param[key].data).cpu()
        # save=False: load param from self.client_model_params -> client_param
        else:
            # load client local param
            if user in self.client_model_params.keys():
                client_param[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()

    def param_client_server(self, user, client_param, save=True, round_participant_params=None):
        # parameters transfer between client and server
        # save=True: save param from client_param -> round_participant_params
        nkey = 'embedding_user.weight'
        keys = [key for key in client_param.keys() if key != nkey]
        if save:
            round_participant_params[user] = {}
            for key in keys:
                round_participant_params[user][key] = copy.deepcopy(client_param[key]).data.cpu()
        # save=False: load param from self.server_model_param -> client_param
        else:
            for key in keys:
                client_param[key] = copy.deepcopy(self.server_model_param[key].data).cuda()

    def load_local_param(self, user):
        # ukey = 'embedding_user.weight'
        user_param_dict = copy.deepcopy(self.getClientModel(user).state_dict())

        if user in self.big_client_list:
            for key in self.big_client_keys:
                user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data)
            for key in self.adapter_keys:
                user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data)
        elif self.has_semantic_embedding(user):
            server_keys = self.small_server_keys
            for key in self.llm_module_keys:
                user_param_dict[key] = copy.deepcopy(self.server_model_param[key].data)
            # Load the small client's semantic embedding.
            user_param_dict = self._load_user_semantic_embedding(user, user_param_dict)
        else:
            server_keys = self.small_server_keys

        if user in self.small_client_list:
            for key in server_keys:
                user_param_dict[key] = copy.deepcopy(self.server_model_param[key].data)

        for key in self.client_keys:
            user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data)

        return user_param_dict

    def proxy_load_local_param(self, user, proxy_model):
        # ukey = 'embedding_user.weight'
        user_param_dict = copy.deepcopy(proxy_model.state_dict())

        for key in self.small_server_keys:
            user_param_dict[key] = copy.deepcopy(self.server_model_param[key].data)

        for key in self.client_keys:
            user_param_dict[key] = copy.deepcopy(self.proxy_model_params[user][key].data)

        return user_param_dict

    def fed_evaluate(self, evaluate_data):
        """evaluate all client models' performance using testing data."""
        y = torch.FloatTensor([1] + [0] * self.config['NUM_NEG'])
        _, test_items = evaluate_data[0], evaluate_data[1]
        _, negative_items = evaluate_data[2], evaluate_data[3]
        if self.config['use_cuda'] is True:
            test_items = test_items.cuda()
            negative_items = negative_items.cuda()
            y = y.cuda()

        test_scores, negative_scores = [], []
        proxy_test_scores, proxy_negative_scores = [], []
        per_user_losses = []
        proxy_per_user_losses = []
        for user in range(self.config['num_users']):
            if user in self.big_client_list:
                proxy_user_model = copy.deepcopy(self.proxy_model)
                user_param_dict = self.proxy_load_local_param(user, proxy_user_model)
                proxy_user_model.load_state_dict(user_param_dict)
                proxy_user_model.eval()

                user_model = copy.deepcopy(self.getClientModel(user))
                user_param_dict = self.load_local_param(user)
            else:
                user_model = copy.deepcopy(self.getClientModel(user))
                user_param_dict = self.load_local_param(user)

            user_model.load_state_dict(user_param_dict)
            user_model.eval()

            with torch.no_grad():
                # obtain user's positive test information.
                test_item = test_items[user: user + 1]
                # obtain user's negative test information.
                negative_item = negative_items[user * self.config['NUM_NEG']: (user + 1) * self.config['NUM_NEG']]
                # perform model prediction.
                if user in self.big_client_list:
                    proxy_test_score = proxy_user_model(test_item)
                    proxy_negative_score = proxy_user_model(negative_item)

                    proxy_test_scores.append(proxy_test_score)
                    proxy_negative_scores.append(proxy_negative_score)

                    test_score = user_model(test_item)
                    negative_score = user_model(negative_item)
                else:
                    use_semantic = self.has_semantic_embedding(user)
                    test_score = user_model(test_item, use_semantic=use_semantic)
                    negative_score = user_model(negative_item, use_semantic=use_semantic)

                    proxy_test_scores.append(test_score)
                    proxy_negative_scores.append(negative_score)

                y_hat = torch.cat((test_score, negative_score))
                loss = self.client_crit(y_hat.view(-1), y)

                if user in self.big_client_list:
                    proxy_y_hat = torch.cat((proxy_test_score, proxy_negative_score))
                    proxy_loss = self.client_crit(proxy_y_hat.view(-1), y)
                    proxy_per_user_losses.append(proxy_loss.item())
                else:
                    proxy_per_user_losses.append(loss.item())

                test_scores.append(test_score)
                negative_scores.append(negative_score)
                per_user_losses.append(loss.item())

        test_scores = torch.cat(test_scores).cpu()
        negative_scores = torch.cat(negative_scores).cpu()

        proxy_test_scores = torch.cat(proxy_test_scores).cpu()
        proxy_negative_scores = torch.cat(proxy_negative_scores).cpu()

        recall, ndcg = compute_metrics(evaluate_data, test_scores, negative_scores, self.config['recall_k'])
        avg_loss = sum(per_user_losses) / self.config['num_users']

        return recall, ndcg, avg_loss, {
            'test_scores': test_scores,
            'negative_scores': negative_scores,
            'per_user_losses': per_user_losses,
            'proxy_test_scores': proxy_test_scores,
            'proxy_negative_scores': proxy_negative_scores,
            'proxy_per_user_losses': proxy_per_user_losses
        }

    def fed_evaluate_small_proxy(self, evaluate_data, evaluate_details):
        test_scores = evaluate_details['proxy_test_scores']
        negative_scores = evaluate_details['proxy_negative_scores']
        per_user_losses = evaluate_details['proxy_per_user_losses']

        # compute the evaluation metrics.
        recall, ndcg = compute_metrics(evaluate_data, test_scores, negative_scores, self.config['recall_k'])
        avg_loss = sum(per_user_losses) / self.config['num_users']
        return recall, ndcg, avg_loss

    def _slice_evaluate_data(self, evaluate_data, user_list):
        """Build evaluate_data for a subset of users without recomputing predictions."""
        user_list = list(user_list)
        evaluate_data_tmp = [tensor.clone() for tensor in evaluate_data]
        evaluate_data_tmp[0], evaluate_data_tmp[1] = evaluate_data[0][user_list], evaluate_data[1][user_list]
        evaluate_data_tmp[2] = torch.cat([
            evaluate_data[2][i * self.config["NUM_NEG"]:(i + 1) * self.config["NUM_NEG"]]
            for i in user_list
        ])
        evaluate_data_tmp[3] = torch.cat([
            evaluate_data[3][i * self.config["NUM_NEG"]:(i + 1) * self.config["NUM_NEG"]]
            for i in user_list
        ])
        return evaluate_data_tmp


    def fed_evaluate_separate(self, evaluate_data, user_list, is_proxy, evaluate_details):
        """evaluate all client models' performance using testing data."""
        if is_proxy:
            test_scores = evaluate_details['proxy_test_scores'][user_list]
            negative_scores = torch.cat([
                evaluate_details['proxy_negative_scores'][i * self.config["NUM_NEG"]:(i + 1) * self.config["NUM_NEG"]]
                for i in user_list
            ])
            per_user_losses = [evaluate_details['proxy_per_user_losses'][i] for i in user_list]
        else:
            test_scores = evaluate_details['test_scores'][user_list]
            negative_scores = torch.cat([
                evaluate_details['negative_scores'][i * self.config["NUM_NEG"]:(i + 1) * self.config["NUM_NEG"]]
                for i in user_list
            ])
            per_user_losses = [evaluate_details['per_user_losses'][i] for i in user_list]

        evaluate_data_tmp = self._slice_evaluate_data(evaluate_data, user_list)
        recall, ndcg = compute_metrics(evaluate_data_tmp, test_scores, negative_scores, self.config['recall_k'])
        return recall, ndcg, sum(per_user_losses) / len(user_list)

    def get_params(self):
        save_params = {
            'server': copy.deepcopy(self.server_model_param),
            'server_big_model': copy.deepcopy(self.server_big_model_param),
            'proxy_model': copy.deepcopy(self.proxy_model_params),
            'client': copy.deepcopy(self.client_model_params)
        }
        return save_params

    def _checkpoint_output_path(self, config):
        configured_path = config.get('save_checkpoint_path', '').strip()
        if configured_path:
            return configured_path
        return os.path.join(
            config.get('folder_path', './log'),
            f"{config['dataset']}_best_param.pt",
        )

    def load_checkpoint(self, checkpoint_path, test_data):
        """Restore the complete federated state before the first round."""
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location='cpu', weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

        required_keys = {
            'server_model_param', 'client_model_params', 'proxy_model_params', 'config',
        }
        missing_keys = required_keys.difference(checkpoint)
        if missing_keys:
            raise KeyError(
                f'Checkpoint is missing required keys: {sorted(missing_keys)}'
            )

        architecture_keys = (
            'dataset', 'num_users', 'num_items', 'small_latent_dim',
            'big_latent_dim', 'small_client_model_layers',
            'big_client_model_layers', 'semantic_high_dim',
            'distribution_adapter_hidden_dim',
        )
        saved_config = checkpoint['config']
        mismatches = {
            key: (saved_config.get(key), self.config.get(key))
            for key in architecture_keys
            if saved_config.get(key) != self.config.get(key)
        }
        if mismatches:
            raise ValueError(
                f'Checkpoint architecture does not match current config: {mismatches}'
            )

        expected_small_keys = set(self.small_server_keys + self.llm_module_keys)
        missing_small_keys = expected_small_keys.difference(
            checkpoint['server_model_param']
        )
        if missing_small_keys:
            raise ValueError(
                'Checkpoint is not compatible with the V3.8 model. '
                f'Missing small/semantic keys={sorted(missing_small_keys)}'
                'Use a checkpoint produced by the V3.8 pretraining stage.'
            )

        expected_users = set(range(self.config['num_users']))
        checkpoint_users = set(checkpoint['client_model_params'])
        if checkpoint_users != expected_users:
            raise ValueError(
                'Checkpoint client parameters do not cover the current users: '
                f'missing={sorted(expected_users - checkpoint_users)}, '
                f'extra={sorted(checkpoint_users - expected_users)}.'
            )
        missing_proxy_users = set(self.big_client_list).difference(
            checkpoint['proxy_model_params']
        )
        if missing_proxy_users:
            raise ValueError(
                'Checkpoint is missing proxy parameters for big clients: '
                f'{sorted(missing_proxy_users)}'
            )

        if 'user_id_mapping' in checkpoint:
            if checkpoint['user_id_mapping'] != self.user_id_mapping:
                raise ValueError('Checkpoint user ID mapping does not match current data.')
        if 'item_id_mapping' in checkpoint:
            if checkpoint['item_id_mapping'] != self.item_id_mapping:
                raise ValueError('Checkpoint item ID mapping does not match current data.')

        self.server_model_param = checkpoint['server_model_param']
        self.client_model_params = checkpoint['client_model_params']
        self.proxy_model_params = checkpoint['proxy_model_params']
        self.checkpoint_loaded = True

        test_data = self.load_client_test_neg_item(checkpoint['big_client_test_neg_item'], test_data)
        logging.info(
            'Loaded checkpoint %s (stage=%s, round=%s).',
            checkpoint_path, checkpoint.get('stage'), checkpoint.get('round'),
        )

        return test_data



    def load_client_test_neg_item(self,big_client_test_neg_item,test_data):
        negative_items = test_data[3]
        for user in self.big_client_list:
            negative_items[user * self.config['NUM_NEG']: (user + 1) * self.config['NUM_NEG']] = big_client_test_neg_item[self.user_id_mapping[user]]
        test_data[3] = negative_items
        return test_data

    def load_small_client_test_neg_item(self,small_client_test_neg_item,test_data):
        negative_items = test_data[3]
        for user in self.small_client_list:
            negative_items[user * self.config['NUM_NEG']: (user + 1) * self.config['NUM_NEG']] = small_client_test_neg_item[self.user_id_mapping[user]]
        test_data[3] = negative_items
        return test_data

    def save_checkpoint(self, checkpoint_path, round_id):
        """Save the V3.7-style federated state plus ID mappings."""
        checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = {
            'stage': (
                'pseudo_finetune'
                if self.config.get('pseudo_phrase', False)
                else 'warmup_complete'
            ),
            'round': round_id,
            'server_model_param': to_cpu_state(self.server_model_param),
            'server_big_model_param': to_cpu_state(
                self.server_big_model_param
            ),
            'client_model_params': {
                user_id: to_cpu_state(model_state)
                for user_id, model_state in self.client_model_params.items()
            },
            'proxy_model_params': {
                user_id: to_cpu_state(model_state)
                for user_id, model_state in self.proxy_model_params.items()
            },
            'config': copy.deepcopy(self.config),
            'user_id_mapping': copy.deepcopy(self.user_id_mapping),
            'item_id_mapping': copy.deepcopy(self.item_id_mapping),
            'interactions_client': copy.deepcopy(self.interactions_client),
            'small_client_list': list(self.small_client_list),
            'big_client_list': list(self.big_client_list),
            'big_client_test_neg_item':self.big_client_test_neg_item
        }
        torch.save(checkpoint, checkpoint_path)

        item_checkpoint = {
            'item_embedding_weight': (
                self.server_model_param['embedding_item.weight']
                .detach().cpu().clone()
            ),
            'item_id_map': copy.deepcopy(self.item_id_mapping),
        }
        item_path = os.path.join(
            checkpoint_dir, f"{self.config['dataset']}_col_emb_item.pt"
        )
        torch.save(item_checkpoint, item_path)
        logging.info('Saved best checkpoint to %s.', checkpoint_path)

    def run_experiment(self, config, sample_generator):
        test_recalls, test_ndcgs = [], []
        small_proxy_test_recalls, small_proxy_test_ndcgs = [], []
        big_test_recalls, big_test_ndcgs = [], []
        proxy_test_recalls, proxy_test_ndcgs = [], []
        small_test_recalls, small_test_ndcgs = [], []
        best_recall, final_test_round, best_param = 0, 0, None
        test_data = sample_generator.test_data

        checkpoint_path = config.get('checkpoint_path', '').strip()
        checkpoint_path = f"./data/{config['dataset']}/{checkpoint_path}"
        if checkpoint_path and config["pseudo_phrase"]:
            test_data = self.load_checkpoint(checkpoint_path,test_data)
        output_checkpoint_path = self._checkpoint_output_path(config)

        for round in range(config['num_round']):
            # break
            logging.info('-' * 80)
            logging.info('-' * 80)
            logging.info('Round {} starts !'.format(round))

            logging.info('-' * 80)
            logging.info('Training phase!')  # Resample training examples.
            all_train_data = sample_generator.store_all_train_data(config['num_negative'])
            train_loss, big_loss, proxy_loss, big_to_proxy_dis_loss, proxy_to_big_dis_loss, distribution_distillation_loss,recon_semantic_loss = self.fed_train_a_round(all_train_data, round)
            logging.info('Trn_Loss={:.5f}'.format(train_loss))
            logging.info('Big_Loss={:.5f}'.format(big_loss))
            logging.info('Proxy_Loss={:.5f}'.format(proxy_loss))
            logging.info('Big_to_Proxy_Dis_Loss={:.5f}'.format(big_to_proxy_dis_loss))
            logging.info('Proxy_to_Big_Dis_Loss={:.5f}'.format(proxy_to_big_dis_loss))
            logging.info('Distribution_Loss={:.5f}'.format(distribution_distillation_loss))
            logging.info('Reconstruction_Loss={:.5f}'.format(recon_semantic_loss))

            logging.info('-' * 80)
            logging.info('Testing phase-Small and Big!')
            test_recall, test_ndcg, test_loss, evaluate_details = self.fed_evaluate(test_data)
            logging.info(result2str('Recall', config['recall_k'], test_recall))
            logging.info(result2str('NDCG', config['recall_k'], test_ndcg))
            logging.info('Tst_Loss={:.5f}'.format(test_loss))
            test_recalls.append(test_recall)
            test_ndcgs.append(test_ndcg)

            logging.info('-' * 80)
            logging.info('Testing phase-Small and Proxy!')
            small_proxy_test_recall, small_proxy_test_ndcg, small_proxy_test_loss = self.fed_evaluate_small_proxy(test_data, evaluate_details)
            logging.info(result2str('Recall', config['recall_k'], small_proxy_test_recall))
            logging.info(result2str('NDCG', config['recall_k'], small_proxy_test_ndcg))
            logging.info('Tst_Loss={:.5f}'.format(small_proxy_test_loss))
            small_proxy_test_recalls.append(small_proxy_test_recall)
            small_proxy_test_ndcgs.append(small_proxy_test_ndcg)


            logging.info('-' * 80)
            logging.info('Separate Testing phase!')
            big_users_list = [user_id for user_id, cnt in self.interactions_client.items() if cnt >= config['split_point']]
            small_users_list = [user_id for user_id, cnt in self.interactions_client.items() if cnt < config['split_point']]
            big_test_recall, big_test_ndcg, big_test_loss = self.fed_evaluate_separate(test_data, big_users_list, False, evaluate_details)
            proxy_test_recall, proxy_test_ndcg, proxy_test_loss = self.fed_evaluate_separate(test_data, big_users_list, True, evaluate_details)
            small_test_recall, small_test_ndcg, small_test_loss = self.fed_evaluate_separate(test_data, small_users_list, False, evaluate_details)
            logging.info(result2str('Big Clients:Recall', config['recall_k'], big_test_recall))
            logging.info(result2str('Big NDCG', config['recall_k'], big_test_ndcg))
            logging.info(result2str('Proxy Model:Recall', config['recall_k'], proxy_test_recall))
            logging.info(result2str('Proxy NDCG', config['recall_k'], proxy_test_ndcg))
            logging.info(result2str('Small Clients:Recall', config['recall_k'], small_test_recall))
            logging.info(result2str('Small NDCG', config['recall_k'], small_test_ndcg))
            big_test_recalls.append(big_test_recall)
            big_test_ndcgs.append(big_test_ndcg)
            proxy_test_recalls.append(proxy_test_recall)
            proxy_test_ndcgs.append(proxy_test_ndcg)
            small_test_recalls.append(small_test_recall)
            small_test_ndcgs.append(small_test_ndcg)

            # Use HR@10 for early stopping.
            if test_recall[0] >= best_recall:
                best_recall = test_recall[0]
                final_test_round = round
                cnt = 0
                self.save_checkpoint(output_checkpoint_path, final_test_round)
                print(f"Saved parameters to {output_checkpoint_path}")
            else:
                cnt += 1
                logging.info(f'Early stop at: {cnt} out of {config["earlystop"]}')
                if cnt >= config['earlystop']:
                    break

        plot_type1([test_recalls, small_proxy_test_recalls,big_test_recalls, proxy_test_recalls, small_test_recalls], "HR", 10, config)
        plot_type1([test_ndcgs, small_proxy_test_ndcgs,big_test_ndcgs, proxy_test_ndcgs,small_test_ndcgs], "NDCG", 10, config)
        plot_type1([test_recalls, small_proxy_test_recalls, big_test_recalls, proxy_test_recalls,small_test_recalls], "HR", 20, config)
        plot_type1([test_ndcgs, small_proxy_test_ndcgs,big_test_ndcgs, proxy_test_ndcgs,small_test_ndcgs], "NDCG", 20, config)

        return test_recalls, test_ndcgs, final_test_round


def result2str(metric, Ks, results):
    return '{}@{} = {:.6f}, {}@{} = {:.6f}'.format(
        metric, Ks[0], results[0],
        metric, Ks[1], results[1])\



class FedTrainer(Trainer):
    """Engine for training & evaluating GMF model"""

    def __init__(self, config):
        self.interactions_client = None
        self.small_client_model = SmallClient(config)
        self.big_client_model = BigClient(config)
        self.proxy_model = ProxyModel(config)

        # Proxy and small-client parameter layouts must match.
        core_keys = [k for k in self.proxy_model.state_dict().keys()]
        core_param_dict = copy.deepcopy(self.proxy_model.state_dict())
        for key in core_keys:
            core_param_dict[key] = self.small_client_model.state_dict()[key]
        self.proxy_model.load_state_dict(core_param_dict)


        if config['use_cuda'] is True:
            use_cuda(True, config['device_id'])
            self.small_client_model.cuda()
            self.proxy_model.cuda()
            self.big_client_model.cuda()

        self.small_mlp_keys = [k for k in self.small_client_model.state_dict().keys() if
                         k.split('.')[0] in ['fc_layers', 'affine_output']]

        self.big_mlp_keys = [k for k in self.big_client_model.state_dict().keys() if
                             k.split('.')[0] in ['fc_layers', 'affine_output']]

        self.adapter_keys = [k for k in self.big_client_model.state_dict().keys() if
                         k.split('.')[0] in ['distribution_adapter']]

        self.llm_module_keys = [k for k in self.small_client_model.state_dict().keys() if
                         k.split('.')[0] in ['semantic_encoder', 'semantic_decoder', 'gate_network']]

        self.small_server_keys = ['embedding_item.weight'] + self.small_mlp_keys  # param saved in server
        self.big_client_keys = ['embedding_item.weight'] + self.big_mlp_keys  # param saved in server
        self.client_keys = ['embedding_user.weight'] # param saved in client
        super(FedTrainer, self).__init__(config)

    def getClientModel(self, user):
        if self.interactions_client[user] >= self.config["split_point"]:
            return self.big_client_model
        else:
            return self.small_client_model
