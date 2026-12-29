"""Exercise staged budget boundaries using the worker's actual calculation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class StagedBudget(unittest.TestCase):
    def test_headroom(self):
        source = (Path(__file__).resolve().parents[1] /
                  'src/models/nemochonk/nemochonk.hip').read_text()
        begin = source.index('        const size_t scratch = (size_t) c_.n_expert * slab_b;')
        end = source.index('    int stage_slots = 0;', begin)
        code = r"""
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <cstddef>
size_t budget(size_t min_free, size_t hbm_budget) {
    struct { int n_expert; } c_{256};
    const size_t slab_b = 1 << 20;
    {
""" + source[begin:end] + r"""
    return hbm_budget;
}
int main() {
    constexpr size_t limit = (size_t{2} << 30) + (256 << 20);
    for (size_t free : {size_t{0}, limit - 1, limit}) {
        try { budget(free, 99); return 1; }
        catch (const std::runtime_error &) {}
    }
    assert(budget(limit + 1, 99) == 1);
    assert(budget(limit + 100, 99) == 99);
    assert(budget(limit + 100, 0) == 0);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'budget'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++17', '-x', 'c++',
                            '-', '-o', str(binary)], input=code, text=True, check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
