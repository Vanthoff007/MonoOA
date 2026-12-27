// Runs the steps around the networks on saved network outputs. No Qualcomm SDK needed; used by
// code/tests/test_rb5_cpp.py to compare with the Python code.
//   replay prep <settings> <w> <h> <frame.bgr> <yolox_out.raw> <midas_out.raw>
//   replay post <settings> <w> <h> <height_m> <pitch> <midas.raw> <reg|obj|cls 0..2: 9 files>
#include <cstdio>
#include <iterator>

#include "pipeline.hpp"
using namespace monooa;

static std::vector<float> read(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  std::vector<float> v(size_t(f.tellg()) / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
  return v;
}
static void write(const char* path, const std::vector<float>& v) {
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), v.size() * 4);
}

int main(int n, char** v) try {
  const std::string mode = n > 1 ? v[1] : "";
  if (!(mode == "prep" && n == 8) && !(mode == "post" && n == 17)) {
    puts("see the comment at the top of replay.cpp");
    return 2;
  }
  const Config cfg{Settings(v[2])};
  const int w = atoi(v[3]), h = atoi(v[4]);
  if (mode == "prep") {
    std::ifstream f(v[5], std::ios::binary);
    std::vector<char> px((std::istreambuf_iterator<char>(f)), {});
    if (px.size() != size_t(w) * h * 3) throw std::runtime_error("frame has the wrong size");
    const Image im{reinterpret_cast<const uint8_t*>(px.data()), w, h};
    std::vector<float> y(416 * 416 * 3), m(256 * 256 * 3);
    YoloxInput(w, h, 416).run(im, y.data());
    MidasInput(w, h, 256).run(im, m.data());
    write(v[6], y);
    write(v[7], m);
    return 0;
  }
  const auto rel = read(v[7]);
  const int side = int(std::lround(std::sqrt(double(rel.size()))));
  std::vector<std::vector<float>> t;
  for (int i = 8; i < 17; i++) t.push_back(read(v[i]));
  std::vector<Head> heads;
  int size = 0;
  for (int k = 0; k < 3; k++) {
    const int cells = int(std::lround(std::sqrt(double(t[k * 3 + 1].size()))));
    if (k == 0) size = cells * 8;
    heads.push_back({t[k * 3].data(), t[k * 3 + 1].data(), t[k * 3 + 2].data(), cells, size / cells});
  }
  auto boxes = decode_boxes(heads, cfg, std::min(float(size) / h, float(size) / w), w, h);
  DepthMap d;
  metres_from_height(rel.data(), side, atof(v[5]), atof(v[6]), w, h, cfg, d);
  for (Box& b : boxes) b.distance = box_distance(d, b, w, h, cfg);
  const Decision a = decide(d, boxes, w, cfg);
  printf("%s %.4f %d\n", name(a.command), a.ahead_m, int(d.ok));
  for (const Box& b : boxes)
    printf("%d %.4f %.3f %.3f %.3f %.3f %.4f\n", b.cls, b.score, b.x1, b.y1, b.x2, b.y2, b.distance);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
