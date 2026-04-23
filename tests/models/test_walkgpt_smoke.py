from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding='utf-8')


def test_walkgpt_registration_smoke():
    model_constant = _read('swift/model/constant.py')
    template_constant = _read('swift/template/constant.py')
    model_init = _read('swift/model/models/__init__.py')
    template_init = _read('swift/template/templates/__init__.py')

    assert "walkgpt = 'walkgpt'" in model_constant
    assert "walkgpt_v1 = 'walkgpt_v1'" in template_constant
    assert 'walkgpt' in model_init
    assert 'walkgpt' in template_init


def test_walkgpt_model_kwargs_passthrough_smoke():
    base_args = _read('swift/arguments/base_args/base_args.py')
    model_args = _read('swift/arguments/base_args/model_args.py')

    assert "base_model_kwargs = dict(getattr(self, 'model_kwargs', None) or {})" in base_args
    assert "call_model_kwargs = res.get('model_kwargs') or {}" in base_args
    assert "res['model_kwargs'] = base_model_kwargs" in base_args
    assert "'model_kwargs': self.model_kwargs," in model_args


def test_walkgpt_examples_smoke():
    sft_script = _read('examples/models/walkgpt/sft.sh')
    infer_script = _read('examples/models/walkgpt/infer.sh')
    eval_script = _read('examples/models/walkgpt/eval.sh')

    assert '--model_type walkgpt' in sft_script
    assert '--template walkgpt_v1' in sft_script
    assert '--model_kwargs' in sft_script

    assert '--infer_backend transformers' in infer_script
    assert '--model_kwargs' in infer_script

    assert '--eval_backend VLMEvalKit' in eval_script
    assert '--model_kwargs' in eval_script
