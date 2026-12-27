// The per-frame steps around the two networks, in plain C++14 with no libraries:
// image preparation, box decoding, metres from the flight height, distances and the command.
// Same maths as code/realtime (prep.py, post.py, height_scale.py, advisor.py);
// code/tests/test_rb5_cpp.py checks that both give the same answers.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace monooa {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr double kPi = 3.14159265358979323846;

// Settings written by code/realtime/prepare_rb5.py from code/configs/default.yaml ("name value").
class Settings {
 public:
  explicit Settings(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open settings " + path);
    std::string name;
    double value;
    while (f >> name >> value) values_[name] = value;
    if (!f.eof()) throw std::runtime_error("bad line in settings " + path);
  }
  double operator[](const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) throw std::runtime_error("setting missing: " + name);
    return it->second;
  }

 private:
  std::map<std::string, double> values_;
};

struct Config {
  int classes;
  float conf, nms;
  float shrink, box_percentile, min_pixels;
  int rows, cols, stride, hold;
  float percentile, slow_m, stop_m, clear_m, person_stop_m, min_cell_fraction, margin;
  double hfov_deg, min_height_m, max_height_m, max_pitch_deg, sample_from_row, inlier_frac,
      min_inlier_frac, max_depth_m, obstacle_height_m;
  int sample_rows, sample_cols, iterations;

  explicit Config(const Settings& s)
      : classes(int(s["detector.num_classes"])), conf(s["detector.conf_threshold"]),
        nms(s["detector.nms_threshold"]), shrink(s["distance.box_shrink"]),
        box_percentile(s["distance.percentile"]), min_pixels(s["distance.min_pixels"]),
        rows(int(s["advisor.rows"])), cols(int(s["advisor.cols"])),
        stride(int(s["advisor.stats_stride"])), hold(int(s["advisor.hold_frames"])),
        percentile(s["advisor.percentile"]), slow_m(s["advisor.slow_m"]), stop_m(s["advisor.stop_m"]),
        clear_m(s["advisor.clear_m"]), person_stop_m(s["advisor.person_stop_m"]),
        min_cell_fraction(s["advisor.min_cell_fraction"]), margin(s["advisor.distance_margin"]),
        hfov_deg(s["height.hfov_deg"]), min_height_m(s["height.min_height_m"]),
        max_height_m(s["height.max_height_m"]), max_pitch_deg(s["height.max_pitch_deg"]),
        sample_from_row(s["height.sample_from_row"]), inlier_frac(s["height.inlier_frac"]),
        min_inlier_frac(s["height.min_inlier_frac"]), max_depth_m(s["height.max_depth_m"]),
        obstacle_height_m(s["height.obstacle_height_m"]), sample_rows(int(s["height.sample_rows"])),
        sample_cols(int(s["height.sample_cols"])), iterations(int(s["height.iterations"])) {}
};

// ---------------------------------------------------------------- images

struct Image {               // BGR, 8 bits per channel, no padding
  const uint8_t* data;
  int w, h;
};

// Resize weights for one axis: `taps` source positions and weights per output pixel.
struct Axis {
  int taps;
  std::vector<int> pos;
  std::vector<float> weight;
  Axis(int from, int to, bool cubic) : taps(cubic ? 4 : 2), pos(to * taps), weight(to * taps) {
    const double scale = double(from) / to;
    for (int i = 0; i < to; i++) {
      const double x = (i + 0.5) * scale - 0.5;
      const int x0 = int(std::floor(x));
      const float t = float(x - x0);
      float w[4];
      if (cubic) {           // same kernel as OpenCV (a = -0.75)
        const float a = -0.75f;
        w[0] = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a;
        w[1] = ((a + 2) * t - (a + 3)) * t * t + 1;
        w[2] = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1;
        w[3] = 1 - w[0] - w[1] - w[2];
      } else {
        w[0] = 1 - t;
        w[1] = t;
      }
      for (int k = 0; k < taps; k++) {
        pos[i * taps + k] = std::min(std::max(x0 + k - (cubic ? 1 : 0), 0), from - 1);
        weight[i * taps + k] = w[k];
      }
    }
  }
};

// Resize to out_w x out_h and write height x width x 3 floats, `row_step` pixels per output row.
// Values are rounded to 0..255 like OpenCV, then multiplied by `scale`.
class Resizer {
 public:
  Resizer(int in_w, int in_h, int out_w, int out_h, bool cubic)
      : in_w_(in_w), in_h_(in_h), out_w_(out_w), out_h_(out_h), x_(in_w, out_w, cubic),
        y_(in_h, out_h, cubic), lines_(size_t(in_h) * out_w * 3), sum_(size_t(out_w) * 3) {}

  void run(const Image& im, float* out, int row_step, float scale, bool to_rgb) {
    if (im.w != in_w_ || im.h != in_h_) throw std::runtime_error("frame size changed");
    std::vector<char> done(in_h_, 0);
    for (int r = 0; r < out_h_; r++) {
      std::fill(sum_.begin(), sum_.end(), 0.f);
      for (int k = 0; k < y_.taps; k++) {
        const int sy = y_.pos[r * y_.taps + k];
        const float w = y_.weight[r * y_.taps + k];
        float* line = &lines_[size_t(sy) * out_w_ * 3];
        if (!done[sy]) {
          horizontal(im.data + size_t(sy) * in_w_ * 3, line);
          done[sy] = 1;
        }
        for (int i = 0; i < out_w_ * 3; i++) sum_[i] += w * line[i];
      }
      float* o = out + size_t(r) * row_step * 3;
      for (int i = 0; i < out_w_ * 3; i++)
        sum_[i] = float(int(std::min(std::max(sum_[i], 0.f), 255.f) + 0.5f)) * scale;
      if (to_rgb) {
        for (int c = 0; c < out_w_; c++) {
          o[c * 3] = sum_[c * 3 + 2];
          o[c * 3 + 1] = sum_[c * 3 + 1];
          o[c * 3 + 2] = sum_[c * 3];
        }
      } else {
        std::copy(sum_.begin(), sum_.end(), o);
      }
    }
  }

 private:
  void horizontal(const uint8_t* in, float* out) const {
    for (int c = 0; c < out_w_; c++) {
      float b = 0, g = 0, r = 0;
      for (int k = 0; k < x_.taps; k++) {
        const uint8_t* p = in + 3 * x_.pos[c * x_.taps + k];
        const float w = x_.weight[c * x_.taps + k];
        b += w * p[0];
        g += w * p[1];
        r += w * p[2];
      }
      out[c * 3] = b;
      out[c * 3 + 1] = g;
      out[c * 3 + 2] = r;
    }
  }
  int in_w_, in_h_, out_w_, out_h_;
  Axis x_, y_;
  std::vector<float> lines_, sum_;
};

// YOLOX input: BGR 0..255, resized to fit the top-left corner, the rest filled with 114.
class YoloxInput {
 public:
  YoloxInput(int w, int h, int size)
      : size_(size), ratio_(std::min(float(size) / h, float(size) / w)),
        resizer_(w, h, int(w * ratio_), int(h * ratio_), false) {}
  float ratio() const { return ratio_; }
  void run(const Image& im, float* out) {
    std::fill(out, out + size_t(size_) * size_ * 3, 114.f);
    resizer_.run(im, out, size_, 1.f, false);
  }

 private:
  int size_;
  float ratio_;
  Resizer resizer_;
};

// MiDaS input: RGB 0..1, squashed to size x size.
class MidasInput {
 public:
  MidasInput(int w, int h, int size) : size_(size), resizer_(w, h, size, size, true) {}
  void run(const Image& im, float* out) { resizer_.run(im, out, size_, 1.f / 255.f, true); }

 private:
  int size_;
  Resizer resizer_;
};

// ---------------------------------------------------------------- numbers

// Linear-interpolated percentile (as numpy); reorders `v`.
inline float percentile(std::vector<float>& v, float q) {
  const double at = q / 100.0 * (v.size() - 1);
  const size_t lo = size_t(at);
  std::nth_element(v.begin(), v.begin() + lo, v.end());
  const float a = v[lo];
  if (lo + 1 >= v.size()) return a;
  const float b = *std::min_element(v.begin() + lo + 1, v.end());
  return float(a + (double(b) - a) * (at - lo));
}

// ---------------------------------------------------------------- detector

struct Box {
  float x1, y1, x2, y2, score;
  int cls;
  float distance;            // metres, nan = unknown
};

// One detector scale: height x width x channels maps, sigmoid already applied to obj and cls.
struct Head {
  const float *reg, *obj, *cls;
  int cells, stride;         // cells per side
};

inline std::vector<Box> decode_boxes(const std::vector<Head>& heads, const Config& c, float ratio,
                                     int frame_w, int frame_h) {
  std::vector<Box> all, kept;
  for (const Head& h : heads) {
    for (int i = 0; i < h.cells * h.cells; i++) {
      if (h.obj[i] < c.conf) continue;         // class scores are at most 1
      const float* cls = h.cls + size_t(i) * c.classes;
      const int id = int(std::max_element(cls, cls + c.classes) - cls);
      const float score = h.obj[i] * cls[id];
      if (!(score >= c.conf)) continue;
      const float* r = h.reg + size_t(i) * 4;
      const float x = (r[0] + i % h.cells) * h.stride, y = (r[1] + i / h.cells) * h.stride;
      const float w = std::exp(r[2]) * h.stride, t = std::exp(r[3]) * h.stride;
      auto lim = [](float v, float hi) { return std::min(std::max(v, 0.f), hi); };
      all.push_back({lim((x - w / 2) / ratio, float(frame_w)), lim((y - t / 2) / ratio, float(frame_h)),
                     lim((x + w / 2) / ratio, float(frame_w)), lim((y + t / 2) / ratio, float(frame_h)),
                     score, id, kNan});
      const Box& b = all.back();
      if (!(b.x2 > b.x1 && b.y2 > b.y1)) all.pop_back();   // lies in the padding
    }
  }
  std::stable_sort(all.begin(), all.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
  auto area = [](const Box& b) { return (b.x2 - b.x1) * (b.y2 - b.y1); };
  for (const Box& b : all) {
    bool keep = true;
    for (const Box& k : kept) {
      if (k.cls != b.cls) continue;
      const float w = std::min(b.x2, k.x2) - std::max(b.x1, k.x1);
      const float h = std::min(b.y2, k.y2) - std::max(b.y1, k.y1);
      if (w > 0 && h > 0 && w * h > c.nms * (area(b) + area(k) - w * h)) {
        keep = false;
        break;
      }
    }
    if (keep) kept.push_back(b);
  }
  return kept;
}

// ---------------------------------------------------------------- depth

struct DepthMap {
  int n = 0;                 // n x n pixels
  bool ok = false;           // false = no usable depth: the command must be STOP
  std::vector<float> metres;
  std::vector<uint8_t> keep; // 1 = above the ground
  double inliers = 0;        // share of sample points that fit the ground
};

inline double row_slope(double row, int n, int frame_w, int frame_h, const Config& c, double pitch) {
  const double half_v = std::tan(c.hfov_deg * kPi / 360.0) * frame_h / frame_w;
  const double p = pitch * kPi / 180.0;
  return (row / (n / 2.0) - 1.0) * half_v * std::cos(p) + std::sin(p);
}

// Metres from MiDaS output and the height above the ground; see code/realtime/height_scale.py.
inline void metres_from_height(const float* rel, int n, double height, double pitch, int frame_w,
                               int frame_h, const Config& c, DepthMap& out) {
  out.n = n;
  out.ok = false;
  out.inliers = 0;
  if (!(height >= c.min_height_m && height <= c.max_height_m)) return;
  if (!(std::fabs(pitch) <= c.max_pitch_deg)) return;
  for (int i = 0; i < n * n; i++)
    if (!std::isfinite(rel[i])) return;

  std::vector<float> x, y;
  const double step = (1.0 - c.sample_from_row) / c.sample_rows;
  for (int i = 0; i < c.sample_rows; i++) {
    const int r = int((c.sample_from_row + i * step) * n);
    const float inv = float(row_slope(r, n, frame_w, frame_h, c, pitch)) / float(height);
    if (!(inv > float(1.0 / c.max_depth_m))) continue;
    for (int j = 0; j < c.sample_cols; j++) {
      x.push_back(rel[r * n + int((j + 0.5) * n / c.sample_cols)]);
      y.push_back(inv);
    }
  }
  const int m = int(x.size());
  if (m == 0 || m < c.sample_rows * c.sample_cols / 4) return;

  const float tol = float(c.inlier_frac);
  auto fits = [&](float a, float b, int k) { return std::fabs(a * x[k] + b - y[k]) < tol * y[k]; };
  uint64_t state = 1;
  auto next = [&] {
    state = (state * 1103515245ull + 12345ull) & 0x7FFFFFFFull;
    return int((state >> 8) % uint64_t(m));
  };
  int best = 0;
  float ba = 0, bb = 0;
  for (int k = 0; k < c.iterations; k++) {
    const int i = next(), j = next();
    const float dx = x[i] - x[j];
    if (std::fabs(dx) < 1e-3f) continue;
    const float a = (y[i] - y[j]) / dx;
    if (!(a > 0)) continue;
    const float b = y[i] - a * x[i];
    int count = 0;
    for (int q = 0; q < m; q++) count += fits(a, b, q);
    if (count > best) {
      best = count;
      ba = a;
      bb = b;
    }
  }
  if (best == 0 || best < c.min_inlier_frac * m) return;
  double xm = 0, ym = 0, sxx = 0, sxy = 0;
  for (int q = 0; q < m; q++)
    if (fits(ba, bb, q)) {
      xm += x[q];
      ym += y[q];
    }
  xm /= best;
  ym /= best;
  for (int q = 0; q < m; q++)
    if (fits(ba, bb, q)) {
      sxx += (x[q] - xm) * (x[q] - xm);
      sxy += (x[q] - xm) * (y[q] - ym);
    }
  if (!(sxx > 0) || !(sxy > 0)) return;
  const float a = float(sxy / sxx), b = float(ym - sxy / sxx * xm), floor = float(1.0 / c.max_depth_m);

  out.metres.resize(size_t(n) * n);
  out.keep.resize(size_t(n) * n);
  for (int r = 0; r < n; r++) {
    const float slope = float(row_slope(r, n, frame_w, frame_h, c, pitch));
    for (int q = r * n; q < (r + 1) * n; q++) {
      const float d = 1.f / std::max(a * rel[q] + b, floor);
      out.metres[q] = d;
      out.keep[q] = float(height) - d * slope > float(c.obstacle_height_m);
    }
  }
  out.inliers = double(best) / m;
  out.ok = true;
}

inline float box_distance(const DepthMap& d, const Box& b, int frame_w, int frame_h, const Config& c) {
  if (!d.ok) return kNan;
  const double sx = double(d.n) / frame_w, sy = double(d.n) / frame_h;
  const double dx = (double(b.x2) - b.x1) * c.shrink, dy = (double(b.y2) - b.y1) * c.shrink;
  auto lim = [&](double v) { return std::min(std::max(int(v), 0), d.n); };
  const int c1 = lim(std::floor((b.x1 + dx) * sx)), c2 = lim(std::ceil((b.x2 - dx) * sx));
  const int r1 = lim(std::floor((b.y1 + dy) * sy)), r2 = lim(std::ceil((b.y2 - dy) * sy));
  std::vector<float> v;
  for (int r = r1; r < r2; r++)
    for (int q = c1; q < c2; q++) v.push_back(d.metres[r * d.n + q]);
  if (double(v.size()) < std::max(1.0, std::nearbyint(c.min_pixels * sx * sy))) return kNan;
  return percentile(v, c.box_percentile);
}

// ---------------------------------------------------------------- command

enum Command { FORWARD, SLOW, LEFT, RIGHT, UP, STOP };
inline const char* name(Command c) {
  static const char* const names[] = {"FORWARD", "SLOW", "LEFT", "RIGHT", "UP", "STOP"};
  return names[c];
}

struct Decision {
  Command command;
  float ahead_m;             // nan when there is no depth
};

// Advice for one frame. Without usable depth it is STOP: nothing is known to be clear.
inline Decision decide(const DepthMap& d, const std::vector<Box>& boxes, int frame_w, const Config& c) {
  if (!d.ok) return {STOP, kNan};
  const int m = (d.n + c.stride - 1) / c.stride, mid = c.cols / 2;
  std::vector<float> s(size_t(c.rows) * c.cols, kInf), v;
  for (int r = 0; r < c.rows; r++)
    for (int q = 0; q < c.cols; q++) {
      const int y1 = m * r / c.rows, y2 = m * (r + 1) / c.rows;
      const int x1 = m * q / c.cols, x2 = m * (q + 1) / c.cols;
      v.clear();
      for (int y = y1; y < y2; y++)
        for (int x = x1; x < x2; x++) {
          const int at = y * c.stride * d.n + x * c.stride;
          if (d.keep[at]) v.push_back(d.metres[at]);
        }
      if (!v.empty() && v.size() >= double(c.min_cell_fraction) * (y2 - y1) * (x2 - x1))
        s[r * c.cols + q] = percentile(v, c.percentile);
    }
  auto nearest = [&](int r1, int r2, int c1, int c2) {
    float best = kInf;
    for (int r = r1; r < r2; r++)
      for (int q = c1; q < c2; q++) best = std::min(best, s[r * c.cols + q]);
    return best;
  };
  const float ahead = nearest(1, c.rows, mid, mid + 1);
  float person = kInf;
  const double left = double(frame_w) * mid / c.cols, right = double(frame_w) * (mid + 1) / c.cols;
  for (const Box& b : boxes) {
    const double centre = (double(b.x1) + b.x2) / 2;
    if (b.cls == 0 && !std::isnan(b.distance) && centre >= left && centre < right)
      person = std::min(person, b.distance);
  }
  if (!(person < c.person_stop_m * c.margin) && !(ahead < c.stop_m * c.margin))
    return {ahead < c.slow_m * c.margin ? SLOW : FORWARD, ahead};
  const std::array<std::pair<Command, float>, 3> options = {
      {{LEFT, nearest(1, c.rows, 0, mid)}, {RIGHT, nearest(1, c.rows, mid + 1, c.cols)},
       {UP, nearest(0, 1, 0, c.cols)}}};
  auto best = options[0];
  for (const auto& o : options)
    if (o.second > best.second) best = o;
  return {best.second >= c.clear_m * c.margin ? best.first : STOP, ahead};
}

// A new command must repeat `hold` frames before it is given; STOP is given at once.
class CommandFilter {
 public:
  explicit CommandFilter(int hold) : hold_(std::max(1, hold)) {}
  Command operator()(Command c) {
    if (current_ < 0 || c == STOP || c == current_) {
      current_ = c;
      count_ = 0;
    } else {
      count_ = c == candidate_ && count_ > 0 ? count_ + 1 : 1;
      candidate_ = c;
      if (count_ >= hold_) {
        current_ = c;
        count_ = 0;
      }
    }
    return Command(current_);
  }

 private:
  int hold_, current_ = -1, candidate_ = -1, count_ = 0;
};

// Flight height and camera pitch: a fixed height, or a CSV "height_m[,pitch_down_deg]" per frame.
class Telemetry {
 public:
  explicit Telemetry(double height) : fixed_(true), rows_{{height, 0.0}} {}
  explicit Telemetry(const std::string& path) : fixed_(false) {
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line) || line.compare(0, 8, "height_m") != 0)
      throw std::runtime_error(path + ": needs height_m as its first column");
    const bool pitch = line.find("pitch_down_deg") != std::string::npos;
    while (std::getline(f, line)) {
      std::stringstream s(line);
      std::string h, p;
      std::getline(s, h, ',');
      if (pitch) std::getline(s, p, ',');
      rows_.push_back({number(h, kNan), number(p, 0.0)});
    }
    if (rows_.empty()) throw std::runtime_error(path + ": no rows");
  }
  // Unknown (nan) past the end of the file, never an old height.
  std::pair<double, double> at(size_t frame) const {
    if (fixed_) return rows_[0];
    return frame < rows_.size() ? rows_[frame] : std::pair<double, double>{kNan, 0.0};
  }

 private:
  static double number(const std::string& s, double empty) {
    return s.find_first_not_of(" \r\t") == std::string::npos ? empty : std::stod(s);
  }
  bool fixed_;
  std::vector<std::pair<double, double>> rows_;
};

}  // namespace monooa
