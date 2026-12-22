"""Parse Qwen4 tool calls with the checkpoint's own parser, qwen4_detector.py.

The detector is an SGLang plugin, but its parsing only needs re and json. This
script gives it small stand-ins for SGLang's base class and result types, runs
it on each case of a cases file and writes the calls as JSON. Qwen4ToolCallTests
compares oiu's parser with that output.

Usage: qwen4_tool_calls.py MODEL_DIRECTORY CASES_JSON OUTPUT_JSON
"""

import importlib.util
import json
import sys
import types
from pathlib import Path


def install_sglang_stand_ins():
    """Register the two SGLang modules the detector imports, with only what it uses."""
    base = types.ModuleType("sglang.srt.function_call.base_format_detector")
    core = types.ModuleType("sglang.srt.function_call.core_types")

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    class StreamingParseResult:
        def __init__(self, normal_text="", calls=None):
            self.normal_text = normal_text
            self.calls = calls or []

    class ToolCallItem:
        def __init__(self, tool_index, name, parameters):
            self.tool_index = tool_index
            self.name = name
            self.parameters = parameters

    base.BaseFormatDetector = BaseFormatDetector
    core.StreamingParseResult = StreamingParseResult
    core.ToolCallItem = ToolCallItem
    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules[base.__name__] = base
    sys.modules[core.__name__] = core


def main(model_directory, cases_path, output_path):
    install_sglang_stand_ins()
    spec = importlib.util.spec_from_file_location("qwen4_detector", Path(model_directory) / "qwen4_detector.py")
    detector_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector_module)
    cases = json.loads(Path(cases_path).read_text())
    results = []
    for case in cases["cases"]:
        parsed = detector_module.Qwen4Detector().detect_and_parse(case["text"], cases["tools"])
        calls = [{"name": call.name, "arguments": json.loads(call.parameters)} for call in parsed.calls]
        results.append({"name": case["name"], "content": parsed.normal_text, "calls": calls})
    Path(output_path).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
