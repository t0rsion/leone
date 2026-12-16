"""Trace pinned DFlash2 convolution and conditional selector arithmetic."""

import math
from types import SimpleNamespace

import dflash_cases
from generate_dflash_bf16 import rounded, weight_record
from qwen35_cases import random_tensor, tensor_record
from test_dflash_feature_ingest import tensor


class ConvolutionTrace:
    def __init__(self, environment, model):
        self.environment = environment
        self.original = environment["_grouped_dynamic_convolve"]
        self.records = []
        self.call = 0
        self.layers = {}
        self.projected = {}
        self.hooks = []
        for name, module in model.named_modules():
            if isinstance(module, environment["GroupedDynamicCausalConv"]):
                for phase in (0, 1):
                    self.layers[module.base_kernel[phase].data_ptr()] = (name, phase, module)
                self.hooks.append(module.kernel_projection.register_forward_hook(
                    self.projection_hook(name, module)))
        environment["_grouped_dynamic_convolve"] = self.convolve

    def projection_hook(self, name, convolution):
        def record(_module, inputs, output):
            groups = inputs[0].shape[-1] // convolution.group_size
            dynamic = output.view(*inputs[0].shape[:-1], 2, convolution.kernel_size, groups)
            self.projected[name] = (inputs[0], dynamic)
        return record

    def convolve(self, hidden, dynamic, base, group_size):
        output = self.original(hidden, dynamic, base, group_size)
        name, phase, _module = self.layers[base.data_ptr()]
        projection_input, complete_dynamic = self.projected[name]
        self.records.append({
            "call": self.call, "weight": name, "phase": phase, "group_size": group_size,
            "input": tensor_record(hidden), "projection_input": tensor_record(projection_input),
            "dynamic": tensor_record(complete_dynamic), "output": tensor_record(output),
        })
        return output

    def close(self):
        self.environment["_grouped_dynamic_convolve"] = self.original
        for hook in self.hooks:
            hook.remove()


def convolution_component(torch, environment, generator, hidden, rows, kernel, group, phase):
    base = rounded(torch, random_tensor(torch, generator, (2, kernel, hidden)) * 0.1)
    base[:, 0] = rounded(torch, base[:, 0] + 1.0)
    source = random_tensor(torch, generator, (1, rows, hidden))
    dynamic = random_tensor(torch, generator, (1, rows, 2, kernel, hidden // group)) * 0.1
    output = environment["_grouped_dynamic_convolve"](
        source, dynamic[..., phase, :, :], base[phase], group)
    return {
        "hidden": hidden, "rows": rows, "kernel": kernel, "group_size": group,
        "phase": phase, "base": weight_record(torch, base),
        "input": tensor_record(source), "dynamic": tensor_record(dynamic),
        "output": tensor_record(output),
    }


class SelectorTorch:
    def __init__(self, torch):
        self.torch = torch
        self.candidates = None
        self.unary = None
        self.adjustments = []

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def topk(self, *args, **kwargs):
        unary, candidates = self.torch.topk(*args, **kwargs)
        self.unary, self.candidates = unary, candidates
        return unary, candidates

    def einsum(self, equation, *values):
        output = self.torch.einsum(equation, *values)
        self.adjustments.append((values, output))
        return output


def selector_positions(torch, trace, path, probabilities, temperature, anchor):
    positions = []
    predecessor = anchor
    for position, (values, adjustment) in enumerate(trace.adjustments):
        scores = trace.unary[:, position] + adjustment
        record = {
            "position": position, "predecessor": predecessor,
            "predecessor_times_hidden": tensor_record(values[0]),
            "successor_codes": tensor_record(values[1]),
            "adjustment": tensor_record(adjustment), "scores": tensor_record(scores),
        }
        if probabilities is not None:
            source_q = probabilities[:, position]
            fp64_q = torch.tensor(
                [fp64_probabilities(row, temperature) for row in scores.tolist()],
                dtype=torch.float64)
            torch.testing.assert_close(source_q.double(), fp64_q, **tolerance())
            record["probabilities"] = tensor_record(source_q)
            record["fp64_probabilities"] = tensor_record(fp64_q)
        predecessor = int(path[0, position])
        positions.append(record)
    return positions


def fp64_probabilities(scores, temperature):
    scaled = [score / temperature for score in scores]
    maximum = max(scaled)
    weights = [math.exp(score - maximum) for score in scaled]
    total = math.fsum(weights)
    probabilities = [weight / total for weight in weights]
    assert abs(math.fsum(probabilities) - 1.0) <= 1e-14
    return probabilities


def selector_case(torch, environment, selector, hidden, logits, anchor, temperature):
    trace = SelectorTorch(torch)
    projected = []
    hook = selector.hidden_projection.register_forward_hook(
        lambda _module, _inputs, output: projected.append(tensor_record(output)))
    environment["torch"] = trace
    try:
        torch.manual_seed(dflash_cases.SEED + 51)
        path, candidates, probabilities = selector.select(
            hidden, logits, torch.tensor([anchor]), temperature)
    finally:
        environment["torch"] = torch
        hook.remove()
    sorted_logits = torch.sort(logits, descending=True, dim=-1).values
    top_k = selector.top_k
    if top_k < logits.shape[-1]:
        assert bool(torch.all(sorted_logits[..., top_k - 1] > sorted_logits[..., top_k]))
    positions = selector_positions(torch, trace, path, probabilities, temperature, anchor)
    return {
        "temperature": temperature, "anchor": anchor, "top_k": top_k,
        "input_hidden": tensor_record(hidden), "logits": tensor_record(logits),
        "projected_hidden": projected[0], "unary": tensor_record(trace.unary),
        "candidates": tensor_record(candidates), "path": tensor_record(path),
        "positions": positions,
    }


def selector_component(torch, environment, generator):
    config = SimpleNamespace(hidden_size=32, vocab_size=97,
                             dflash_config={"selector_rank": 256, "selector_top_k": 16})
    selector = environment["CandidateSelector"](config)
    dflash_cases.initialize(torch, generator, selector)
    for parameter in selector.parameters():
        parameter.copy_(rounded(torch, parameter))
    hidden = random_tensor(torch, generator, (1, 7, config.hidden_size))
    logits = random_tensor(torch, generator, (1, 7, config.vocab_size))
    weights = {name: weight_record(torch, value) for name, value in selector.state_dict().items()}
    cases = [selector_case(torch, environment, selector, hidden, logits, 96, 0.8)]
    return {"weights": weights, "cases": cases}


def trace_blocks(torch, environment, model, config, fixture):
    cache = dflash_cases.make_cache(environment, config)
    trace = ConvolutionTrace(environment, model)
    selectors = []
    try:
        for index, call in enumerate(fixture["calls"]):
            trace.call = index
            hidden = model(position_ids=torch.tensor([call["positions"]]),
                           noise_embedding=tensor(torch, call["noise_embedding"]),
                           target_hidden=tensor(torch, call["target_features"]),
                           past_key_values=cache, use_cache=True)
            torch.testing.assert_close(hidden, tensor(torch, call["hidden"]), **tolerance())
            cache.crop(-call["block_size"])
            for temperature in (0.0, 0.8):
                record = selector_case(torch, environment, model.candidate_selector,
                                       hidden[:, 1:], tensor(torch, call["logits"])[:, 1:],
                                       call["token_ids"][0], temperature)
                record["call"] = index
                selectors.append(record)
    finally:
        trace.close()
    return trace.records, selectors


def tolerance():
    return {"atol": dflash_cases.TOLERANCE["absolute"],
            "rtol": dflash_cases.TOLERANCE["relative"]}
