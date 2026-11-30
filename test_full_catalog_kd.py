"""Small deterministic checks; no dataset or full experiment is needed."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from config import get_config
from trainer import FedTrainer
from utils import detect_param_change, seed_all


def small_config(**overrides):
    with patch.object(sys, 'argv', ['test']):
        config = get_config()
    config.update(num_users=2, num_items=11, big_latent_dim=4,
                  small_latent_dim=2, big_client_model_layers=[8, 6, 4],
                  small_client_model_layers=[4, 2], semantic_high_dim=3,
                  distribution_adapter_hidden_dim=3, split_point=3,
                  big_local_epoch=3, batch_size=2, full_catalog_batch_size=4,
                  lr_client=0.001, lr_eta=2, use_cuda=False)
    config.update(overrides)
    return config


def setup_trainer(config, cls=FedTrainer):
    trainer = cls(copy.deepcopy(config))
    trainer.big_client_list = [0]
    trainer.small_client_list = [1]
    trainer.interactions_client = {0: 3, 1: 1}
    trainer.clients_weight = {0: 0.75, 1: 0.25}
    trainer.small_clients_weight = {1: 1.0}
    trainer.big_clients_weight = {0: 1.0}
    trainer.user_id_mapping = {0: 'big', 1: 'small'}
    trainer.semantic_emb = {'small': np.array([0.2, 0.3, 0.4], dtype=np.float32)}
    return trainer


TRAIN_DATA = [
    {0: [0] * 4, 1: [1] * 2},
    {0: [0, 1, 2, 3], 1: [4, 5]},
    {0: [1., 0., 1., 0.], 1: [1., 0.]},
    {0: [0.] * 4, 1: [0.] * 2},
]


class FullCatalogKDTests(unittest.TestCase):
    def test_chunked_update_matches_independent_global_kl(self):
        torch.manual_seed(53)
        trainer = setup_trainer(small_config())
        initial = copy.deepcopy(trainer.big_client_model).double()
        teacher = copy.deepcopy(trainer.proxy_model).double()
        teacher_state = copy.deepcopy(teacher.state_dict())
        expected = copy.deepcopy(initial)
        optimizers = trainer.get_big_optimizer(expected)
        items = torch.arange(11)
        temperature = trainer.config['proxy_to_big_temp']
        _, student_logits = expected(items, False, True)
        with torch.no_grad():
            _, teacher_logits = teacher(items, False, True)
            log_p = torch.log_softmax(teacher_logits.flatten() / temperature, dim=0)
        log_q = torch.log_softmax(student_logits.flatten() / temperature, dim=0)
        reference_loss = (log_p.exp() * (log_p - log_q)).sum()
        reference_loss = reference_loss * temperature ** 2 * trainer.config['proxy_to_big_weight']
        reference_loss.backward()
        torch.nn.utils.clip_grad_norm_(expected.parameters(), 5)
        for optimizer in optimizers:
            optimizer.step()

        for chunk_size in [1, 4, 11, 20]:
            with self.subTest(chunk_size=chunk_size):
                trainer.config['full_catalog_batch_size'] = chunk_size
                actual = copy.deepcopy(initial)
                actual_optimizers = trainer.get_big_optimizer(actual)
                with patch.object(actual_optimizers[0], 'step', wraps=actual_optimizers[0].step) as step:
                    loss = trainer.fed_train_big_full_catalog_kd(actual, actual_optimizers, teacher)
                    self.assertEqual(step.call_count, 1)
                self.assertAlmostEqual(loss, reference_loss.item(), places=12)
                for key, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[key], rtol=1e-10, atol=1e-12)
                # All rows, including those absent from TRAIN_DATA, receive a gradient.
                self.assertTrue((actual.embedding_item.weight.grad.norm(dim=1) > 0).all())
                self.assertTrue((actual.embedding_item.weight != initial.embedding_item.weight).any(dim=1).all())
        for key, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(value, teacher_state[key]))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_two_rounds_use_frozen_start_teacher_once_and_save_big_locally(self):
        seed_all(71)
        trainer = setup_trainer(small_config())
        original_kd = trainer.fed_train_big_full_catalog_kd
        for round_id in range(2):
            expected_teacher = (copy.deepcopy(trainer.proxy_model.state_dict()) if round_id == 0
                                else trainer.proxy_load_local_param(0, trainer.proxy_model))
            big_before = (copy.deepcopy(trainer.big_client_model.state_dict()) if round_id == 0
                          else copy.deepcopy(trainer.client_model_params[0]))
            captured = {}

            def check_kd(model, optimizers, teacher):
                self.assertFalse(teacher.training)
                self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
                for key, value in expected_teacher.items():
                    self.assertTrue(torch.equal(value, teacher.state_dict()[key]))
                # BCE only visits items 0..3, leaving these other rows untouched.
                self.assertTrue(torch.equal(model.embedding_item.weight[4:], big_before['embedding_item.weight'][4:]))
                captured['loss'] = original_kd(model, optimizers, teacher)
                captured['state'] = copy.deepcopy(model.state_dict())
                return captured['loss']

            with patch.object(trainer, 'fed_train_big_full_catalog_kd', side_effect=check_kd) as kd:
                losses = trainer.fed_train_a_round(TRAIN_DATA, round_id)
            self.assertEqual(kd.call_count, 1)  # Not one call per local epoch/batch.
            self.assertTrue(np.isfinite(losses).all())
            self.assertAlmostEqual(losses[4], captured['loss'])
            self.assertEqual(trainer.server_big_model_param, {})
            for key, value in captured['state'].items():
                self.assertTrue(torch.equal(value.cpu(), trainer.client_model_params[0][key]))
            torch.testing.assert_close(
                trainer.load_local_param(0)['embedding_item.weight'],
                captured['state']['embedding_item.weight'], rtol=0, atol=0)
            self.assertTrue((trainer.client_model_params[0]['embedding_item.weight'][4:]
                             != big_before['embedding_item.weight'][4:]).any(dim=1).all())

    def test_disabled_kd_matches_v394_for_two_rounds(self):
        # Compare complete local/server states against the unchanged source version.
        source = Path(__file__).resolve().parent.parent / 'FedNCF-V3.9.4' / 'trainer.py'
        spec = importlib.util.spec_from_file_location('v394_trainer', source)
        baseline_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline_module)
        config = small_config(proxy_to_big_weight=0)
        seed_all(91)
        baseline = setup_trainer(config, baseline_module.FedTrainer)
        seed_all(91)
        actual = setup_trainer(config)
        for round_id in range(2):
            seed_all(100 + round_id)
            expected_losses = baseline.fed_train_a_round(TRAIN_DATA, round_id)
            seed_all(100 + round_id)
            actual_losses = actual.fed_train_a_round(TRAIN_DATA, round_id)
            self.assertEqual(expected_losses, actual_losses)
            for attr in ['client_model_params', 'proxy_model_params']:
                for user, state in getattr(baseline, attr).items():
                    for key, value in state.items():
                        self.assertTrue(torch.equal(value, getattr(actual, attr)[user][key]), (attr, user, key))
            for key, value in baseline.server_model_param.items():
                self.assertTrue(torch.equal(value, actual.server_model_param[key]), key)

    def test_new_cli_option_passes_legacy_config_report(self):
        with patch.object(sys, 'argv', ['test', '--full_catalog_batch_size', '7', '--big_local_epoch', '5']):
            config = get_config()
            detect_param_change(config)
        self.assertEqual(config['full_catalog_batch_size'], 7)
        self.assertEqual(config['big_local_epoch'], 5)
        with patch.object(sys, 'argv', ['test', '--full_catalog_batch_size', '0']):
            with self.assertRaises(ValueError):
                get_config()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
