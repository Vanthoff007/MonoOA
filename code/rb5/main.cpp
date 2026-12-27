// The whole pipeline on the RB5: frame in, drone command out. Depth (MiDaS Small) runs on the GPU
// in 16-bit, the detector (YOLOX-Tiny, 8-bit) on the DSP, both at the same time.
//
//   monooa_rb5 <settings> <depth.dlc> <detector.dlc> <frames.bgr> <w> <h> <height_m or telemetry.csv>
//              <period_ms> <seconds> <log.csv> [high | balanced | saver]   (power profile, default balanced)
//
// frames.bgr holds raw 8-bit BGR frames one after the other; they are repeated until the time is up.
// Advice only: nothing here talks to a flight controller, and there is no camera capture yet.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <future>
#include <memory>
#include <thread>

#include "DlContainer/IDlContainer.hpp"
#include "DlSystem/DlError.hpp"
#include "DlSystem/ITensorFactory.hpp"
#include "DlSystem/TensorMap.hpp"
#include "SNPE/SNPE.hpp"
#include "SNPE/SNPEBuilder.hpp"
#include "SNPE/SNPEFactory.hpp"
#include "pipeline.hpp"
using namespace monooa;
using Clock = std::chrono::steady_clock;

constexpr int kDetSize = 416, kDepthSize = 256;
static std::atomic<bool> g_stop{false};

static double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// One network with its input tensor. Outputs are copied to plain float vectors by name.
class Net {
 public:
  // wanted: output names to compute; empty = the last layer only.
  Net(const std::string& path, DlSystem::Runtime_t runtime, DlSystem::PerformanceProfile_t profile,
      size_t input_size,
      const std::vector<std::string>& wanted = {}) {
    box_ = DlContainer::IDlContainer::open(DlSystem::String(path.c_str()));
    if (!box_) throw std::runtime_error("cannot open model " + path);
    DlSystem::RuntimeList order;
    order.add(runtime);      // only this one: no silent fallback to the CPU
    SNPE::SNPEBuilder builder(box_.get());
    builder.setRuntimeProcessorOrder(order)
        .setPerformanceProfile(profile);
    DlSystem::StringList names;
    for (const auto& name : wanted) names.append(name.c_str());
    if (!wanted.empty()) builder.setOutputTensors(names);
    net_ = builder.build();
    if (!net_) throw std::runtime_error("cannot load " + path + ": " + DlSystem::getLastErrorString());
    const auto shape = net_->getInputDimensions();
    if (!shape) throw std::runtime_error(path + ": no input shape");
    tensor_ = SNPE::SNPEFactory::getTensorFactory().createTensor(*shape);
    if (!tensor_ || tensor_->getSize() != input_size)
      throw std::runtime_error(path + ": unexpected input size");
    input.resize(input_size);
  }
  void run() {
    std::copy(input.begin(), input.end(), tensor_->begin());
    DlSystem::TensorMap out;
    if (!net_->execute(tensor_.get(), out))
      throw std::runtime_error(std::string("inference failed: ") + DlSystem::getLastErrorString());
    const DlSystem::StringList names = out.getTensorNames();
    for (const char* n : names) {
      const DlSystem::ITensor* t = out.getTensor(n);
      std::vector<float>& v = outputs[n];
      v.resize(t->getSize());
      std::copy(t->cbegin(), t->cend(), v.begin());
    }
  }
  // Output by name, with its size checked. SNPE may add ":0" to a name.
  const std::vector<float>& output(const std::string& name, size_t size) const {
    for (const auto& o : outputs)
      if (o.first == name || o.first == name + ":0" || name.empty()) {
        if (o.second.size() != size) throw std::runtime_error("unexpected size of output " + o.first);
        return o.second;
      }
    throw std::runtime_error("model has no output " + name);
  }
  std::vector<float> input;
  std::map<std::string, std::vector<float>> outputs;

 private:
  std::unique_ptr<DlContainer::IDlContainer> box_;
  std::unique_ptr<SNPE::SNPE> net_;
  std::unique_ptr<DlSystem::ITensor> tensor_;
};

static Telemetry open_telemetry(const std::string& s) {
  char* end = nullptr;
  const double h = std::strtod(s.c_str(), &end);
  return end && *end == 0 ? Telemetry(h) : Telemetry(s);
}

static DlSystem::PerformanceProfile_t power_profile(const std::string& s) {
  if (s == "high") return DlSystem::PerformanceProfile_t::HIGH_PERFORMANCE;
  if (s == "balanced") return DlSystem::PerformanceProfile_t::BALANCED;
  if (s == "saver") return DlSystem::PerformanceProfile_t::POWER_SAVER;
  throw std::runtime_error("unknown power profile " + s);
}

int main(int n, char** v) try {
  if (n != 11 && n != 12) {
    puts("see the comment at the top of main.cpp for the arguments");
    return 2;
  }
  const Config cfg{Settings(v[1])};
  const int w = std::stoi(v[5]), h = std::stoi(v[6]);
  const Telemetry telemetry = open_telemetry(v[7]);
  const auto period = std::chrono::microseconds(int64_t(std::stod(v[8]) * 1000));
  const double seconds = std::stod(v[9]);
  std::ifstream frames(v[4], std::ios::binary | std::ios::ate);
  const size_t frame_bytes = size_t(w) * h * 3;
  const size_t count = frames ? size_t(frames.tellg()) / frame_bytes : 0;
  if (w <= 0 || h <= 0 || count == 0) throw std::runtime_error("no frames in " + std::string(v[4]));
  std::signal(SIGTERM, [](int) { g_stop = true; });
  std::signal(SIGINT, [](int) { g_stop = true; });

  const auto profile = power_profile(n == 12 ? v[11] : "balanced");
  Net depth_net(v[2], DlSystem::Runtime_t::GPU_FLOAT16, profile, size_t(kDepthSize) * kDepthSize * 3);
  Net det_net(v[3], DlSystem::Runtime_t::DSP_FIXED8_TF, profile, size_t(kDetSize) * kDetSize * 3,
              {"reg0", "obj0", "cls0", "reg1", "obj1", "cls1", "reg2", "obj2", "cls2"});
  MidasInput depth_in(w, h, kDepthSize);
  YoloxInput det_in(w, h, kDetSize);
  CommandFilter filter(cfg.hold);
  std::vector<char> pixels(frame_bytes);
  DepthMap depth;
  const std::unique_ptr<FILE, int (*)(FILE*)> log(std::fopen(v[10], "w"), std::fclose);
  if (!log) throw std::runtime_error("cannot write " + std::string(v[10]));
  fprintf(log.get(), "t,frame,height_m,advice,command,ahead_m,depth_ok,boxes,people,"
                     "depth_prep_ms,depth_ms,det_prep_ms,det_ms,post_ms,total_ms\n");
  const auto start = Clock::now();
  auto next = start;
  size_t done = 0, late = 0;
  for (size_t k = 0; !g_stop; k++) {
    const size_t f = k % count;
    frames.clear();
    frames.seekg(std::streamoff(f * frame_bytes));
    if (!frames.read(pixels.data(), std::streamsize(frame_bytes))) throw std::runtime_error("frame read failed");
    const auto t0 = Clock::now();                 // the frame has arrived
    if (ms(start, t0) > seconds * 1e3) break;
    const Image im{reinterpret_cast<const uint8_t*>(pixels.data()), w, h};
    double det_prep = 0, det_ms = 0;
    auto det = std::async(std::launch::async, [&] {
      const auto a = Clock::now();
      det_in.run(im, det_net.input.data());
      const auto b = Clock::now();
      det_net.run();
      det_prep = ms(a, b);
      det_ms = ms(b, Clock::now());
    });
    depth_in.run(im, depth_net.input.data());
    const auto t1 = Clock::now();
    depth_net.run();
    const auto t2 = Clock::now();
    det.get();                                    // rethrows a detector error
    const auto t3 = Clock::now();

    const std::pair<double, double> state = telemetry.at(f);
    metres_from_height(depth_net.output("", size_t(kDepthSize) * kDepthSize).data(), kDepthSize,
                       state.first, state.second, w, h, cfg, depth);
    std::vector<Head> heads;
    for (int s = 0; s < 3; s++) {
      const int stride = 8 << s, cells = kDetSize / stride;
      const size_t m = size_t(cells) * cells;
      const std::string id = std::to_string(s);
      heads.push_back({det_net.output("reg" + id, m * 4).data(), det_net.output("obj" + id, m).data(),
                       det_net.output("cls" + id, m * cfg.classes).data(), cells, stride});
    }
    auto boxes = decode_boxes(heads, cfg, det_in.ratio(), w, h);
    int people = 0;
    for (Box& b : boxes) {
      b.distance = box_distance(depth, b, w, h, cfg);
      people += b.cls == 0;
    }
    const Decision advice = decide(depth, boxes, w, cfg);
    const Command command = filter(advice.command);
    const auto t4 = Clock::now();
    fprintf(log.get(), "%.3f,%zu,%.2f,%s,%s,%.2f,%d,%zu,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
            ms(start, t0) / 1e3, f, state.first, name(advice.command), name(command), advice.ahead_m,
            int(depth.ok), boxes.size(), people, ms(t0, t1), ms(t1, t2), det_prep, det_ms, ms(t3, t4),
            ms(t0, t4));
    done++;
    next += period;
    if (next < t4) {
      late++;
      next = t4;
    }
    std::this_thread::sleep_until(next);
  }
  const double took = ms(start, Clock::now()) / 1e3;
  printf("frames %zu, %.2f per second, late %zu%s\n", done, done / took, late, g_stop ? ", stopped early" : "");
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
