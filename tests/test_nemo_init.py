"""Exercise staged budget boundaries using the worker's actual calculation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class StagedBudget(unittest.TestCase):
    def test_headroom(self):
        headers = Path(__file__).resolve().parents[1] / 'src/models/nemochonk'
        code = r"""
#include "nemo_stage_budget.h"
#include <cassert>
using namespace g9;
int main() {
    constexpr size_t base = NEMO_STAGE_RESERVE;
    for (size_t free : {size_t{0}, base - 1, base + 9}) {
        try { nemo_stage_budget(free, 99, 100, 10, false); return 1; }
        catch (const std::runtime_error &) {}
    }
    assert(nemo_stage_budget(base + 10, 99, 100, 10, false) == 0);
    assert(nemo_stage_budget(base + 11, 99, 100, 10, false) == 1);
    assert(nemo_stage_budget(base + 100, 100, 100, 10, false) == 100);
    assert(nemo_stage_budget(base + 100, 100, 100, 10, true) == 90);
    assert(nemo_stage_budget(base + 100, 50, 100, 10, false) == 50);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'budget'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++17', '-I', str(headers), '-x', 'c++',
                            '-', '-o', str(binary)], input=code, text=True, check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
