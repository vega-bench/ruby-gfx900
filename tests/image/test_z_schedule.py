"""CPU-only Diffusers integration probe. No tokenizer, weights or VAE."""
import unittest


class ScheduleTest(unittest.TestCase):
    def test_terminal_call(self):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline

        class Probe(torch.nn.Module):
            in_channels = 16
            dtype = torch.float32
            device = torch.device('cpu')

            def forward(self, images, times, prompts, return_dict):
                calls.append(times.item())
                return ([torch.ones_like(x) for x in images],)

        class Pipeline(ZImagePipeline):
            @property
            def _execution_device(self):
                return torch.device('cpu')

        calls, states = [], []

        def record(pipe, index, time, values):
            states.append(values['latents'].clone())
            return values

        pipe = Pipeline(vae=None, text_encoder=None, tokenizer=None, transformer=Probe(),
                        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=False))
        pipe.set_progress_bar_config(disable=True)
        noise = torch.zeros(1, 16, 64, 64)
        pipe(prompt_embeds=[torch.zeros(2, 2560)], height=512, width=512, latents=noise,
             guidance_scale=0.0, num_inference_steps=9, output_type='latent',
             callback_on_step_end=record)
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(states), 9)
        self.assertEqual(calls[-1], 1.0)
        self.assertTrue(torch.equal(states[-2], states[-1]))
        for i, state in enumerate(states):
            t = (8 - min(i + 1, 8)) / 8
            expected = 1 - 3*t/(1 + 2*t)
            torch.testing.assert_close(state, torch.full_like(state, expected), atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
