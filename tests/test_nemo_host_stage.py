"""Exercise the actual Nemo staging code on CPU with deferred DMA copies."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class HostStage(unittest.TestCase):
    def test_layer_reuse(self):
        source = (Path(__file__).resolve().parents[1] /
                  'src/models/nemochonk/nemochonk.hip').read_text()
        stage = source[source.index('    void stage_selected('):source.index('    DevBuf d_up_ptrs;')]
        slots = source[source.index('    uint8_t * gtt_slot_host('):]
        slots = slots[:slots.index('\n};')]
        case = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
#define G9_CK(x) x
int hipMemcpyHostToDevice, st;
std::vector<std::function<void()>> queue;
int copies = 0;
void hipMemcpyAsync(void * dst, void * src, size_t n, int, int) {
    queue.push_back([=] { std::memcpy(dst, src, n); });
    ++copies;
}
void hipStreamSynchronize(int) {
    for (auto & f : queue) f();
    queue.clear();
}
struct Card {
    bool cold_store = true;
    int cold_width = 34, batch = 16;
    size_t slab_bytes = 3;
    std::vector<int> cold_slot;
    std::vector<int> has_cold{1,1,0};
    size_t gtt_off[3]{0,34,68};
    uint8_t host[204]{}, dev[99]{}, transfer[48]{}; uint8_t *gtt_host = host, *gtt_dev = dev;
""" + stage + slots + r"""
};
int main() {
    Card card;
    std::vector<int> ids;
    for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < 34; ++i) {
            card.cold_slot.push_back(i - 1); // slot -1 is already in HBM
            if (!m) { ids.push_back(i); ids.push_back(i); }
            if (i) std::memset(card.gtt_slot_host(m, i-1), 40*m+i, 3);
        }
        card.stage_selected(m, ids.data(), ids.size());
        assert(queue.empty() && copies == (m+1)*33);
        for (int i=0; i<99; ++i) assert(card.gtt_dev[i] == 40*m + 1 + i/3);
    }
    card.stage_selected(2, nullptr, 1);
    assert(copies == 66);
    for (int bad : {-1, 34}) {
        int route[] = {1, bad};
        try { card.stage_selected(0, route, 2); return 1; }
        catch (const std::runtime_error &) {}
        assert(queue.empty() && copies == 66);
    }
}
"""
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'test'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++17', '-x', 'c++',
                            '-', '-o', str(binary)], input=case, text=True, check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
