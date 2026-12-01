// =============================================================================
// Projection_AI — SW runtime v0.3
//
// Потоки:
//   1) поток камеры    — только читает кадры и раздаёт их (без копирования);
//   2) поток записи    — кодирует видео, чтобы запись не тормозила камеру;
//   3) основной поток  — датчик движения → детектор → классификатор →
//                        постобработка → действие → окно.
//
// Сборка:   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
// Запуск:   ./build/projection_ai --config config.json
// Запись:   ./build/projection_ai --person p03 --purpose train --consent --protocol all --hand right --light dim --room room2
// Видео:    ./build/projection_ai --video file.mp4 --headless --bench   (прогон записи вместо камеры)
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#ifdef __APPLE__
#include <ApplicationServices/ApplicationServices.h>
#endif

namespace proj_ai {

// -----------------------------------------------------------------------------
// Время и мелкие помощники
// -----------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

inline int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

inline double elapsedMs(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string wallTimeStamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

// Убираем из строки символы, которые ломают имена файлов. "_" оставляем (no_gesture),
// поэтому поля в имени записи разделяются двойным "__".
std::string safeName(std::string s) {
    for (char& c : s) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') c = '-';
    }
    while (s.find("__") != std::string::npos) s.replace(s.find("__"), 2, "_");
    return s.empty() ? "na" : s;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    size_t k = static_cast<size_t>(p * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

// -----------------------------------------------------------------------------
// Конфиг. Значения по умолчанию — здесь, всё можно переопределить в config.json.
// -----------------------------------------------------------------------------

struct PipelineConfig {
    // Камера
    int camera_index = 0;
    int cam_width = 640;
    int cam_height = 480;
    double cam_fps = 60.0;      // просим у камеры; что она реально даст — видно в консоли
    bool cam_mjpg = true;       // MJPG почти всегда позволяет больше FPS, чем сырой YUYV
    bool mirror = true;
    int num_threads = -1;       // потоки OpenCV; -1 = по умолчанию

    // Запись
    std::string record_mode = "all_frames";  // "all_frames" (каждый кадр 1 раз) | "constant_fps" (только просмотр)
    std::string record_codec = "MJPG";       // "MJPG" (.avi, качество задаётся) | "avc1" | "mp4v" (.mp4)
    int record_quality = 95;                 // качество MJPG, 0..100
    double record_fps = 30.0;   // constant_fps: FPS файла; all_frames: запасной FPS заголовка
    std::string record_dir = "recordings";
    double min_free_gb = 2.0;   // меньше места на диске — запись не начинается
    // Протокол записи: «приготовься → жест → опусти руку»
    int proto_countdown_ms = 2000;
    int proto_active_ms = 3000;
    int proto_rest_ms = 1500;
    int proto_reps = 2;
    int proto_swipe_countdown_ms = 1500;
    int proto_swipe_active_ms = 1500;
    int proto_swipe_reps = 5;

    // Откуда загружен конфиг (пишется в метаданные записи)
    std::string config_path;
    std::string config_version;

    // Детектор руки
    std::string detector_path;
    cv::Size det_size{320, 320};
    bool det_letterbox = true;
    bool det_rgb = true;
    cv::Scalar det_mean{0, 0, 0};           // как у классификатора: (x/255 − mean) / std
    cv::Scalar det_std{1, 1, 1};
    std::string det_format = "xyxy_score";  // "xyxy_score" | "yolov8" | "boxes_scores"
    bool det_normalized = false;            // координаты в долях 0..1, а не в пикселях входа
    std::string det_boxes_output = "boxes"; // для "boxes_scores"
    std::string det_scores_output = "scores";
    bool det_background_class = true;       // в scores класс 0 — фон
    float det_conf = 0.55f;
    float det_nms = 0.45f;
    int det_interval = 2;       // пока рука найдена, детектор запускается раз в N кадров
    int search_interval = 2;    // пока руки нет — ищем её раз в N кадров (экономит CPU)

    // Классификатор
    std::string classifier_path;
    cv::Size cls_size{224, 224};
    bool cls_rgb = true;
    cv::Scalar cls_mean{0.485, 0.456, 0.406};  // в порядке каналов модели
    cv::Scalar cls_std{0.229, 0.224, 0.225};
    bool cls_output_logits = true;
    float temperature = 1.0f;
    float bbox_expand = 1.35f;
    bool square_crop = false;   // делать кроп квадратным (по большей стороне бокса)

    std::vector<std::string> classes = {
        "no_gesture", "like", "dislike", "palm", "fist", "peace", "ok", "rock", "call"};
    // Заполняется после загрузки конфига. Если у модели нет класса no_gesture,
    // он добавляется в конец списка «виртуально» (модель его не выдаёт).
    int none_idx = 0;
    size_t model_classes = 9;
    float default_threshold = 0.85f;
    std::map<std::string, float> thresholds;  // пороги по классам

    // Сглаживание и срабатывание
    float ema_alpha = 0.45f;
    int hold_ms = 350;
    int cooldown_ms = 700;
    int release_ms = 150;       // сколько жест должен «отпуститься», прежде чем сработает снова
    float still_ratio = 0.3f;   // статичный жест — только если рука сдвинулась меньше 0.3 размера руки

    // Свайпы
    std::string swipe_pose = "palm";
    float swipe_min_dist_ratio = 1.5f;
    int swipe_min_ms = 250;
    int swipe_max_ms = 1000;
    int swipe_gap_ms = 150;     // допустимый «провал» позы (смаз)
    float swipe_dir_ratio = 2.0f;

    // Датчик движения
    double pixel_diff = 12.0;
    double motion_area_percent = 0.15;
    int grace_ms = 700;

    // Действия
    std::map<std::string, std::string> actions = {
        {"SWIPE_LEFT", "key:left"}, {"SWIPE_RIGHT", "key:right"},
        {"SWIPE_UP", "key:up"},     {"SWIPE_DOWN", "key:down"},
        {"fist", "key:space"}};

    float thresholdFor(const std::string& cls) const {
        auto it = thresholds.find(cls);
        return it != thresholds.end() ? it->second : default_threshold;
    }
};

namespace cfgio {

template <class T>
void read(const cv::FileNode& n, const char* key, T& out) {
    cv::FileNode v = n[key];
    if (!v.empty()) v >> out;
}

inline void read(const cv::FileNode& n, const char* key, bool& out) {
    cv::FileNode v = n[key];
    if (!v.empty()) out = static_cast<int>(v) != 0;
}

inline void readSize(const cv::FileNode& n, const char* w, const char* h, cv::Size& out) {
    read(n, w, out.width);
    read(n, h, out.height);
}

inline void readScalar(const cv::FileNode& n, const char* key, cv::Scalar& out) {
    cv::FileNode v = n[key];
    if (v.empty()) return;
    std::vector<double> vals;
    v >> vals;
    for (size_t i = 0; i < vals.size() && i < 4; ++i) out[static_cast<int>(i)] = vals[i];
}

}  // namespace cfgio

void finalizeClasses(PipelineConfig& c) {
    auto it = std::find(c.classes.begin(), c.classes.end(), "no_gesture");
    if (it == c.classes.end()) {
        c.model_classes = c.classes.size();
        c.classes.push_back("no_gesture");
        c.none_idx = static_cast<int>(c.classes.size()) - 1;
    } else {
        c.none_idx = static_cast<int>(it - c.classes.begin());
        c.model_classes = c.classes.size();
    }
}

bool loadConfig(const std::string& path, PipelineConfig& c) {
    if (!std::filesystem::exists(path)) {
        std::cout << "[CFG] " << path << " не найден — использую значения по умолчанию.\n";
        finalizeClasses(c);
        return false;
    }
    try {
        cv::FileStorage fs(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
        if (!fs.isOpened()) throw std::runtime_error("не удалось открыть");
        using namespace cfgio;
        cv::FileNode r = fs.root();

        cv::FileNode cam = r["camera"];
        read(cam, "index", c.camera_index);
        read(cam, "width", c.cam_width);
        read(cam, "height", c.cam_height);
        read(cam, "fps", c.cam_fps);
        read(cam, "mjpg", c.cam_mjpg);
        read(cam, "mirror", c.mirror);
        read(r, "num_threads", c.num_threads);
        read(r, "version", c.config_version);
        cv::FileNode rec = r["recording"];
        read(rec, "fps", c.record_fps);
        read(rec, "mode", c.record_mode);
        read(rec, "codec", c.record_codec);
        read(rec, "quality", c.record_quality);
        read(rec, "dir", c.record_dir);
        read(rec, "min_free_gb", c.min_free_gb);
        cv::FileNode pr = rec["protocol"];
        read(pr, "countdown_ms", c.proto_countdown_ms);
        read(pr, "active_ms", c.proto_active_ms);
        read(pr, "rest_ms", c.proto_rest_ms);
        read(pr, "reps", c.proto_reps);
        read(pr, "swipe_countdown_ms", c.proto_swipe_countdown_ms);
        read(pr, "swipe_active_ms", c.proto_swipe_active_ms);
        read(pr, "swipe_reps", c.proto_swipe_reps);

        cv::FileNode det = r["detector"];
        read(det, "path", c.detector_path);
        readSize(det, "input_w", "input_h", c.det_size);
        read(det, "letterbox", c.det_letterbox);
        std::string det_color;
        read(det, "color", det_color);
        if (!det_color.empty()) c.det_rgb = (det_color == "RGB");
        readScalar(det, "mean", c.det_mean);
        readScalar(det, "std", c.det_std);
        read(det, "output_format", c.det_format);
        read(det, "normalized", c.det_normalized);
        read(det, "boxes_output", c.det_boxes_output);
        read(det, "scores_output", c.det_scores_output);
        read(det, "background_class", c.det_background_class);
        read(det, "conf_threshold", c.det_conf);
        read(det, "nms_threshold", c.det_nms);
        read(det, "interval", c.det_interval);
        read(det, "search_interval", c.search_interval);

        cv::FileNode cls = r["classifier"];
        read(cls, "path", c.classifier_path);
        readSize(cls, "input_w", "input_h", c.cls_size);
        std::string color;
        read(cls, "color", color);
        if (!color.empty()) c.cls_rgb = (color == "RGB");
        readScalar(cls, "mean", c.cls_mean);
        readScalar(cls, "std", c.cls_std);
        std::string output;
        read(cls, "output", output);
        if (!output.empty()) c.cls_output_logits = (output == "logits");
        read(cls, "temperature", c.temperature);
        read(cls, "bbox_expand", c.bbox_expand);
        read(cls, "square_crop", c.square_crop);

        cv::FileNode classes = r["classes"];
        if (!classes.empty()) {
            c.classes.clear();
            classes >> c.classes;
        }

        cv::FileNode th = r["thresholds"];
        for (auto it = th.begin(); it != th.end(); ++it) {
            cv::FileNode n = *it;
            if (n.name() == "default") c.default_threshold = static_cast<float>(n.real());
            else c.thresholds[n.name()] = static_cast<float>(n.real());
        }

        cv::FileNode sm = r["smoothing"];
        read(sm, "ema_alpha", c.ema_alpha);
        read(sm, "hold_ms", c.hold_ms);
        read(sm, "cooldown_ms", c.cooldown_ms);
        read(sm, "release_ms", c.release_ms);
        read(sm, "still_ratio", c.still_ratio);

        cv::FileNode sw = r["swipe"];
        read(sw, "pose", c.swipe_pose);
        read(sw, "min_dist_ratio", c.swipe_min_dist_ratio);
        read(sw, "min_ms", c.swipe_min_ms);
        read(sw, "max_ms", c.swipe_max_ms);
        read(sw, "gap_ms", c.swipe_gap_ms);
        read(sw, "dir_ratio", c.swipe_dir_ratio);

        cv::FileNode mg = r["motion_gate"];
        read(mg, "pixel_diff", c.pixel_diff);
        read(mg, "area_percent", c.motion_area_percent);
        read(mg, "grace_ms", c.grace_ms);

        cv::FileNode act = r["actions"];
        if (!act.empty()) {
            c.actions.clear();
            for (auto it = act.begin(); it != act.end(); ++it) {
                cv::FileNode n = *it;
                c.actions[n.name()] = static_cast<std::string>(n);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[CFG] Ошибка в " << path << ": " << e.what() << "\n";
        finalizeClasses(c);
        return false;
    }

    finalizeClasses(c);
    c.config_path = path;
    c.record_quality = std::clamp(c.record_quality, 0, 100);
    if (c.record_mode != "all_frames" && c.record_mode != "constant_fps") {
        std::cerr << "[CFG] recording.mode = \"" << c.record_mode << "\" не знаю — использую all_frames\n";
        c.record_mode = "all_frames";
    }
    c.det_interval = std::max(1, c.det_interval);
    c.search_interval = std::max(1, c.search_interval);
    std::cout << "[CFG] Загружен " << path << " (" << c.model_classes << " классов у модели)\n";
    return true;
}

// -----------------------------------------------------------------------------
// Кадр. cv::Mat внутри — «умный указатель»: копирование Frame не копирует пиксели.
// Правило: кадр из камеры только ЧИТАЕМ. Рисуем — на своей копии.
// -----------------------------------------------------------------------------

struct Frame {
    cv::Mat image;
    int64_t t_ms = 0;   // момент захвата
    uint64_t id = 0;    // номер кадра
};

// -----------------------------------------------------------------------------
// Запись датасета (v0.3).
//   * all_frames (по умолчанию): каждый кадр камеры пишется ровно ОДИН раз — без повторов
//     и пропусков. Настоящее время кадра — в _frames.csv (src_time_ms), FPS в заголовке
//     видео — номинальный. constant_fps — старый режим «ровно N FPS» (повторы/пропуски),
//     годится только для просмотра, не для обучения.
//   * У каждого кадра есть метка (колонка label): её ставит протокол записи или пробел.
//     Служебные метки: ignore — подготовка/переход, rest — рука опущена между жестами.
//   * Отрезки с одной меткой — в _segments.csv (для событийных метрик golden-теста).
//   * Метаданные — в .json через cv::FileStorage (строки экранируются), строка в manifest.csv.
// Кадры приходят из потока камеры, а кодируются в своём потоке.
// -----------------------------------------------------------------------------

const char* const kAppVersion = "sw-0.3";
const char* const kLabelIgnore = "ignore";
const char* const kLabelRest = "rest";
const std::vector<std::string> kSwipeLabels = {"SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN"};
const std::vector<std::string> kPurposes = {"train", "golden", "negatives"};

inline const char* osName() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#else
    return "linux";
#endif
}

inline bool contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

inline bool isSwipe(const std::string& s) { return contains(kSwipeLabels, s); }

std::vector<std::string> splitList(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream iss(s);
    while (std::getline(iss, cur, sep)) {
        cur.erase(0, cur.find_first_not_of(" \t"));
        cur.erase(cur.find_last_not_of(" \t") + 1);
        if (!cur.empty()) out.push_back(cur);
    }
    return out;
}

// Что можно записывать: классы из конфига (включая no_gesture) и свайпы.
std::vector<std::string> recordableLabels(const PipelineConfig& c) {
    std::vector<std::string> v = c.classes;
    for (const auto& s : kSwipeLabels) if (!contains(v, s)) v.push_back(s);
    return v;
}

// "all" → все жесты конфига (кроме no_gesture) и все свайпы.
std::vector<std::string> expandProtocol(const std::string& spec, const PipelineConfig& c) {
    if (spec != "all") return splitList(spec);
    std::vector<std::string> v;
    for (const auto& s : c.classes) if (s != "no_gesture") v.push_back(s);
    v.insert(v.end(), kSwipeLabels.begin(), kSwipeLabels.end());
    return v;
}

struct RecordMeta {
    // Задаёт человек (флаги запуска)
    std::string person;          // обязателен
    std::string session = "s1";
    std::string gesture;         // ручной режим: жест для отрезков, отмеченных пробелом
    std::string protocol;        // протокол: список жестов через запятую или "all"
    std::string purpose;         // train | golden | negatives — обязателен
    std::string hand = "any";
    std::string light = "any";
    std::string room = "any";
    bool consent = false;        // человек согласен на запись — обязателен
    // Заполняет программа
    std::string camera_backend;
    cv::Size camera_size;
    double camera_fps_reported = 0.0;
    double camera_fps_measured = 0.0;
};

// Пустая строка — всё в порядке, иначе — почему запись нельзя начинать.
std::string validateMeta(const RecordMeta& m, const PipelineConfig& c) {
    if (!m.consent) return "нет согласия человека на запись: добавь --consent (после того как человек согласился)";
    if (m.person.empty()) return "не указан человек: --person p03";
    if (!contains(kPurposes, m.purpose)) return "не указано назначение записи: --purpose train | golden | negatives";
    const auto labels = recordableLabels(c);
    auto known = [&](const std::string& g) -> std::string {
        if (contains(labels, g)) return "";
        std::string all;
        for (const auto& l : labels) all += (all.empty() ? "" : ", ") + l;
        return "неизвестный жест \"" + g + "\". Допустимы: " + all;
    };
    if (m.purpose == "negatives") {
        if (!m.protocol.empty()) return "для --purpose negatives протокол не нужен: это запись обычной работы за ПК";
        if (!m.gesture.empty() && m.gesture != "no_gesture") return "для --purpose negatives жест должен быть no_gesture";
        return "";
    }
    if (!m.protocol.empty()) {
        const auto items = expandProtocol(m.protocol, c);
        if (items.empty()) return "пустой протокол";
        for (const auto& g : items) if (auto e = known(g); !e.empty()) return e;
        return "";
    }
    if (m.gesture.empty()) return "укажи жест (--gesture like) или протокол (--protocol like,SWIPE_LEFT или all)";
    return known(m.gesture);
}

// Поле CSV в кавычках (кавычки внутри удваиваются).
inline std::string csvField(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) out += (ch == '"') ? std::string("\"\"") : std::string(1, ch);
    return out + "\"";
}

class FrameRecorder {
public:
    ~FrameRecorder() { stop(); }

    // Пустая строка — запись идёт, иначе — причина отказа (запись не начата).
    // nominal_fps — FPS камеры (для заголовка видео в режиме all_frames).
    std::string start(cv::Size size, double nominal_fps, const RecordMeta& meta, const PipelineConfig& cfg,
                      const std::string& initial_label) {
        if (active_.load()) return "";
        if (std::string err = validateMeta(meta, cfg); !err.empty()) return err;

        std::error_code ec;
        std::filesystem::create_directories(cfg.record_dir, ec);
        const auto sp = std::filesystem::space(cfg.record_dir, ec);
        if (!ec && static_cast<double>(sp.available) < cfg.min_free_gb * 1e9) {
            return cv::format("мало места на диске: свободно %.1f ГБ, нужно не меньше %.1f ГБ (recording.min_free_gb)",
                              sp.available / 1e9, cfg.min_free_gb);
        }

        constant_fps_ = (cfg.record_mode == "constant_fps");
        fps_ = constant_fps_ ? cfg.record_fps : (nominal_fps > 1.0 ? std::round(nominal_fps) : cfg.record_fps);
        const std::string what = meta.protocol.empty() ? (meta.gesture.empty() ? "no_gesture" : meta.gesture)
                                                       : "protocol";
        // Поля разделены двойным "__": одиночное "_" остаётся внутри названий (no_gesture).
        base_ = cfg.record_dir + "/" + safeName(meta.person) + "__" + safeName(meta.session) + "__" +
                safeName(meta.purpose) + "__" + safeName(what) + "__" + safeName(meta.hand) + "__" +
                safeName(meta.light) + "__" + safeName(meta.room) + "__" + wallTimeStamp();
        if (!openWriter(cfg, size)) return "не удалось открыть VideoWriter (" + base_ + ")";

        ts_.open(base_ + "_frames.csv");
        ts_ << "out_frame,out_time_ms,src_frame_id,src_time_ms,label\n";

        meta_ = meta;
        cfg_path_ = cfg.config_path;
        cfg_version_ = cfg.config_version;
        quality_ = cfg.record_quality;
        size_ = size;
        started_ = wallTimeStamp();
        t0_ = -1;
        written_ = 0;
        received_ = dropped_ = duplicated_ = overflow_ = 0;
        prev_ = Item{};
        segments_.clear();
        label_frames_.clear();
        seg_open_ = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            queue_ = {};
            stop_flag_ = false;
            label_ = initial_label;
        }
        worker_ = std::thread(&FrameRecorder::writerLoop, this);
        active_.store(true);
        std::cout << "[REC] Запись: " << path_ << " (" << codec_ << ", " << fps_ << " FPS, режим "
                  << (constant_fps_ ? "constant_fps" : "all_frames") << ")\n";
        return "";
    }

    // Метка для следующих кадров. Можно звать из любого потока.
    void setLabel(const std::string& label) {
        std::lock_guard<std::mutex> lock(mtx_);
        label_ = label;
    }
    std::string label() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return label_;
    }

    // Вызывается из потока камеры. Ничего не кодирует, только кладёт кадр в очередь.
    void push(const Frame& f) {
        if (!active_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (stop_flag_) return;
            if (queue_.size() >= kMaxQueue) {
                ++overflow_;  // диск не успевает — честно считаем потерю
                return;
            }
            queue_.push(Item{f, label_});
        }
        cv_.notify_one();
    }

    void stop() {
        if (!active_.exchange(false)) return;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_flag_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();  // поток допишет всё из очереди
        writer_.release();
        ts_.close();
        closeSegment();
        writeSegments();
        writeMeta();
        appendManifest();

        std::cout << "[REC] Готово: " << path_ << "\n      " << written_ << " кадров, " << std::fixed
                  << std::setprecision(1) << durationSec() << " с. Получено " << received_ << ", пропущено "
                  << dropped_ << ", повторено " << duplicated_ << ", переполнение очереди " << overflow_ << "\n";
        std::cout << "      Метки:";
        for (const auto& [l, n] : label_frames_) std::cout << " " << l << "=" << n;
        std::cout << "\n";
        if (overflow_ > 0) std::cerr << "[REC] ВНИМАНИЕ: диск не успевал, " << overflow_ << " кадров потеряно.\n";
        if (meta_.purpose != "negatives") {
            bool has_gesture = false;
            for (const auto& [l, n] : label_frames_)
                if (l != kLabelIgnore && l != kLabelRest && n > 0) has_gesture = true;
            if (!has_gesture)
                std::cerr << "[REC] ВНИМАНИЕ: ни одного кадра с жестом. В ручном режиме отмечай жест пробелом.\n";
        }
    }

    bool active() const { return active_.load(); }
    int64_t written() const { return written_.load(); }
    const std::string& basePath() const { return base_; }
    const std::string& videoPath() const { return path_; }
    const std::string& codec() const { return codec_; }

private:
    struct Item {
        Frame f;
        std::string label;
    };
    struct Segment {
        std::string label;
        int64_t start_frame = 0, end_frame = 0, start_ms = 0, end_ms = 0;
    };

    static constexpr size_t kMaxQueue = 120;  // ~4 с при 30 FPS

    bool openWriter(const PipelineConfig& cfg, cv::Size size) {
        if (cfg.record_codec == "MJPG") {
            // Встроенный в OpenCV MJPEG-кодер: есть в любой сборке, качество задаётся явно.
            path_ = base_ + ".avi";
            const std::vector<int> params = {cv::VIDEOWRITER_PROP_QUALITY, cfg.record_quality};
            if (writer_.open(path_, cv::CAP_OPENCV_MJPEG, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps_, size,
                             params)) {
                codec_ = "MJPG";
                return true;
            }
            std::cerr << "[REC] ВНИМАНИЕ: MJPG не открылся, пробую mp4.\n";
        }
        path_ = base_ + ".mp4";
        std::vector<std::string> order = {"avc1", "mp4v"};
        if (cfg.record_codec == "mp4v") order = {"mp4v"};
        for (const auto& cc : order) {
            if (writer_.open(path_, cv::VideoWriter::fourcc(cc[0], cc[1], cc[2], cc[3]), fps_, size, true)) {
                codec_ = cc;
                if (cc != cfg.record_codec)
                    std::cerr << "[REC] ВНИМАНИЕ: кодек " << cfg.record_codec << " недоступен, пишу в " << cc
                              << ". Качество хуже — для golden-теста лучше MJPG.\n";
                return true;
            }
        }
        return false;
    }

    void writerLoop() {
        while (true) {
            Item it;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_.wait(lock, [&] { return stop_flag_ || !queue_.empty(); });
                if (queue_.empty()) break;  // stop_flag_ и очередь пуста
                it = std::move(queue_.front());
                queue_.pop();
            }
            ++received_;
            if (it.f.image.size() != size_) continue;
            if (t0_ < 0) t0_ = it.f.t_ms;
            if (constant_fps_) writeConstantFps(it);
            else writeOne(it);
        }
    }

    // Старый режим: слот k имеет время t0 + k/fps. Быстрее — пропуск, медленнее — повтор.
    void writeConstantFps(const Item& it) {
        const int64_t target = static_cast<int64_t>(std::floor((it.f.t_ms - t0_) * fps_ / 1000.0)) + 1;
        if (written_ >= target) {
            ++dropped_;
            return;
        }
        while (written_ < target - 1 && !prev_.f.image.empty()) {
            writeOne(prev_);
            ++duplicated_;
        }
        writeOne(it);
        prev_ = it;
    }

    void writeOne(const Item& it) {
        writer_.write(it.f.image);
        const int64_t k = written_;
        const int64_t src_ms = it.f.t_ms - t0_;
        ts_ << k << "," << static_cast<int64_t>(std::llround(k * 1000.0 / fps_)) << "," << it.f.id << "," << src_ms
            << "," << it.label << "\n";
        ++written_;
        ++label_frames_[it.label];

        if (!seg_open_ || seg_.label != it.label) {
            closeSegment();
            seg_ = Segment{it.label, k, k, src_ms, src_ms};
            seg_open_ = true;
        } else {
            seg_.end_frame = k;
            seg_.end_ms = src_ms;
        }
    }

    void closeSegment() {
        if (seg_open_) segments_.push_back(seg_);
        seg_open_ = false;
    }

    double durationSec() const {
        if (segments_.empty()) return 0.0;
        return (segments_.back().end_ms - segments_.front().start_ms) / 1000.0;
    }

    void writeSegments() const {
        std::ofstream s(base_ + "_segments.csv");
        s << "segment,label,start_frame,end_frame,start_ms,end_ms,duration_ms\n";
        for (size_t i = 0; i < segments_.size(); ++i) {
            const auto& g = segments_[i];
            s << i << "," << g.label << "," << g.start_frame << "," << g.end_frame << "," << g.start_ms << ","
              << g.end_ms << "," << (g.end_ms - g.start_ms) << "\n";
        }
    }

    // cv::FileStorage сам экранирует строки, поэтому JSON не ломается от кавычек.
    void writeMeta() const {
        cv::FileStorage fs(base_ + ".json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        fs << "app_version" << kAppVersion;
        fs << "config_path" << cfg_path_;
        fs << "config_version" << cfg_version_;
        fs << "os" << osName();
        fs << "started" << started_;
        fs << "person_id" << meta_.person;
        fs << "session" << meta_.session;
        fs << "purpose" << meta_.purpose;
        fs << "gesture" << meta_.gesture;
        fs << "protocol" << meta_.protocol;
        fs << "hand" << meta_.hand;
        fs << "light" << meta_.light;
        fs << "room" << meta_.room;
        fs << "consent" << (meta_.consent ? 1 : 0);
        fs << "video" << std::filesystem::path(path_).filename().string();
        fs << "codec" << codec_;
        fs << "quality" << (codec_ == "MJPG" ? quality_ : -1);
        fs << "record_mode" << (constant_fps_ ? "constant_fps" : "all_frames");
        fs << "fps_header" << fps_;
        fs << "width" << size_.width;
        fs << "height" << size_.height;
        fs << "camera_backend" << meta_.camera_backend;
        fs << "camera_width" << meta_.camera_size.width;
        fs << "camera_height" << meta_.camera_size.height;
        fs << "camera_fps_reported" << meta_.camera_fps_reported;
        fs << "camera_fps_measured" << meta_.camera_fps_measured;
        fs << "frames_written" << static_cast<int>(written_.load());
        fs << "frames_received" << static_cast<int>(received_);
        fs << "frames_dropped" << static_cast<int>(dropped_);
        fs << "frames_duplicated" << static_cast<int>(duplicated_);
        fs << "queue_overflow" << static_cast<int>(overflow_);
        fs << "duration_s" << durationSec();
        fs << "mirrored" << 0;
        fs << "label_frames" << "[";
        for (const auto& [l, n] : label_frames_) fs << "{" << "label" << l << "frames" << static_cast<int>(n) << "}";
        fs << "]";
        fs << "time_source" << "_frames.csv: src_time_ms";
    }

    void appendManifest() const {
        const std::string path = std::filesystem::path(base_).parent_path().string() + "/manifest.csv";
        const bool fresh = !std::filesystem::exists(path);
        std::ofstream m(path, std::ios::app);
        if (fresh)
            m << "video,person,session,purpose,gesture,protocol,hand,light,room,frames,duration_s,fps_header,codec,"
                 "width,height,started,app_version\n";
        m << csvField(std::filesystem::path(path_).filename().string()) << "," << csvField(meta_.person) << ","
          << csvField(meta_.session) << "," << csvField(meta_.purpose) << "," << csvField(meta_.gesture) << ","
          << csvField(meta_.protocol) << "," << csvField(meta_.hand) << "," << csvField(meta_.light) << ","
          << csvField(meta_.room) << "," << written_ << "," << std::fixed << std::setprecision(2) << durationSec()
          << "," << fps_ << "," << codec_ << "," << size_.width << "," << size_.height << "," << started_ << ","
          << kAppVersion << "\n";
    }

    std::atomic<bool> active_{false};
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::queue<Item> queue_;
    bool stop_flag_ = false;
    std::string label_;
    std::thread worker_;

    cv::VideoWriter writer_;
    std::ofstream ts_;
    std::string base_, path_, codec_, started_, cfg_path_, cfg_version_;
    RecordMeta meta_;
    bool constant_fps_ = false;
    int quality_ = 95;
    double fps_ = 30.0;
    cv::Size size_;
    int64_t t0_ = -1;
    Item prev_;
    std::atomic<int64_t> written_{0};
    int64_t received_ = 0, dropped_ = 0, duplicated_ = 0, overflow_ = 0;
    std::vector<Segment> segments_;
    Segment seg_;
    bool seg_open_ = false;
    std::map<std::string, int64_t> label_frames_;
};

// -----------------------------------------------------------------------------
// Протокол записи: «приготовься → покажи жест → опусти руку», без перезапуска программы.
// Метка кадров меняется автоматически: ignore → жест → rest.
// -----------------------------------------------------------------------------

class RecordingProtocol {
public:
    struct Step {
        std::string label;   // метка кадров на этом шаге
        int dur_ms = 0;
        std::string gesture; // какой жест готовим / показываем
        int rep = 0, reps = 0;
    };

    void build(const std::vector<std::string>& gestures, const PipelineConfig& c) {
        steps_.clear();
        for (const auto& g : gestures) {
            const bool sw = isSwipe(g);
            const int reps = std::max(1, sw ? c.proto_swipe_reps : c.proto_reps);
            for (int r = 1; r <= reps; ++r) {
                steps_.push_back({kLabelIgnore, sw ? c.proto_swipe_countdown_ms : c.proto_countdown_ms, g, r, reps});
                steps_.push_back({g, sw ? c.proto_swipe_active_ms : c.proto_active_ms, g, r, reps});
                steps_.push_back({kLabelRest, c.proto_rest_ms, g, r, reps});
            }
        }
        idx_ = 0;
        step_start_ = -1;
    }

    bool empty() const { return steps_.empty(); }
    bool running() const { return step_start_ >= 0 && idx_ < steps_.size(); }
    bool done() const { return step_start_ >= 0 && idx_ >= steps_.size(); }
    const Step& current() const { return steps_[std::min(idx_, steps_.size() - 1)]; }

    void start(int64_t t) {
        idx_ = 0;
        step_start_ = t;
    }

    // true — шаг сменился (или протокол закончился).
    bool update(int64_t t) {
        if (!running()) return false;
        bool changed = false;
        while (idx_ < steps_.size() && t - step_start_ >= steps_[idx_].dur_ms) {
            step_start_ += steps_[idx_].dur_ms;
            ++idx_;
            changed = true;
        }
        return changed;
    }

    double totalSec() const {
        double ms = 0;
        for (const auto& s : steps_) ms += s.dur_ms;
        return ms / 1000.0;
    }

    // Текст на экран. Только ASCII: шрифты OpenCV не умеют кириллицу.
    std::string screenText(int64_t t) const {
        if (!running()) return "";
        const Step& s = current();
        const std::string rep = " (" + std::to_string(s.rep) + "/" + std::to_string(s.reps) + ")";
        if (s.label == kLabelIgnore) {
            const int left = static_cast<int>(std::ceil((s.dur_ms - (t - step_start_)) / 1000.0));
            return "GET READY: " + s.gesture + rep + "  " + std::to_string(std::max(1, left));
        }
        if (s.label == kLabelRest) return "HAND DOWN";
        return (isSwipe(s.gesture) ? "DO ONE " : "SHOW ") + s.gesture + " NOW" + rep;
    }

    // Текст в консоль (по-русски).
    std::string consoleText() const {
        if (!running()) return "Протокол закончен.";
        const Step& s = current();
        const std::string rep = " (" + std::to_string(s.rep) + "/" + std::to_string(s.reps) + ")";
        if (s.label == kLabelIgnore) return "Приготовься: " + s.gesture + rep;
        if (s.label == kLabelRest) return "Опусти руку";
        return (isSwipe(s.gesture) ? "Сделай ОДИН свайп: " : "Покажи и держи: ") + s.gesture + rep;
    }

private:
    std::vector<Step> steps_;
    size_t idx_ = 0;
    int64_t step_start_ = -1;
};

// Время кадров записи из <имя>_frames.csv (src_time_ms). Пусто — файла нет.
std::vector<int64_t> loadFrameTimes(const std::string& video_path) {
    std::filesystem::path p(video_path);
    const auto csv = p.parent_path() / (p.stem().string() + "_frames.csv");
    std::vector<int64_t> times;
    std::ifstream in(csv);
    if (!in) return times;
    std::string line;
    std::getline(in, line);
    const auto header = splitList(line);
    const auto col = std::find(header.begin(), header.end(), "src_time_ms") - header.begin();
    if (col >= static_cast<long>(header.size())) return times;
    while (std::getline(in, line)) {
        const auto cells = splitList(line);
        if (static_cast<long>(cells.size()) > col) times.push_back(std::stoll(cells[col]));
    }
    return times;
}

// -----------------------------------------------------------------------------
// Камера в отдельном потоке. Каждый кадр — новый буфер, поэтому его можно
// одновременно отдать и в запись, и в обработку без копирования.
// -----------------------------------------------------------------------------

class AsyncCamera {
public:
    ~AsyncCamera() { close(); }

    bool open(const PipelineConfig& cfg) {
        cap_.open(cfg.camera_index);
        if (!cap_.isOpened()) return false;
        // Порядок важен: сначала формат, потом размер и FPS.
        if (cfg.cam_mjpg) cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg.cam_width);
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.cam_height);
        cap_.set(cv::CAP_PROP_FPS, cfg.cam_fps);
        cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
        backend_ = cap_.getBackendName();
        size_ = cv::Size(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
                         static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)));
        reported_fps_ = cap_.get(cv::CAP_PROP_FPS);

        std::cout << "[CAM] Камера (" << backend_ << ") отдала: " << cap_.get(cv::CAP_PROP_FRAME_WIDTH) << "x"
                  << cap_.get(cv::CAP_PROP_FRAME_HEIGHT) << " @ " << cap_.get(cv::CAP_PROP_FPS)
                  << " FPS (заявлено драйвером; реальный FPS — на экране)\n";

        running_.store(true);
        worker_ = std::thread(&AsyncCamera::loop, this);
        return true;
    }

    void close() {
        running_.store(false);
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        if (cap_.isOpened()) cap_.release();
    }

    void setRecorder(FrameRecorder* r) { recorder_.store(r); }

    // Ждём кадр новее last_id. Возвращает false по таймауту.
    bool waitNext(Frame& out, uint64_t last_id, int timeout_ms) {
        std::unique_lock<std::mutex> lock(mtx_);
        bool ok = cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                               [&] { return latest_.id > last_id || !running_.load(); });
        if (!ok || latest_.id <= last_id) return false;
        out = latest_;  // без копирования пикселей
        return true;
    }

    double fps() const { return fps_.load(); }
    const std::string& backend() const { return backend_; }
    cv::Size size() const { return size_; }
    double reportedFps() const { return reported_fps_; }

private:
    void loop() {
        int64_t prev_t = 0;
        double fps = 0.0;
        uint64_t id = 0;
        while (running_.load()) {
            cv::Mat img;  // новый буфер на каждый кадр (см. комментарий к классу)
            if (!cap_.read(img) || img.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            Frame f{img, nowMs(), ++id};

            if (prev_t > 0 && f.t_ms > prev_t) {
                double inst = 1000.0 / static_cast<double>(f.t_ms - prev_t);
                fps = (fps == 0.0) ? inst : 0.1 * inst + 0.9 * fps;
                fps_.store(fps);
            }
            prev_t = f.t_ms;

            if (FrameRecorder* r = recorder_.load()) r->push(f);
            {
                std::lock_guard<std::mutex> lock(mtx_);
                latest_ = f;
            }
            cv_.notify_one();
        }
    }

    cv::VideoCapture cap_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::mutex mtx_;
    std::condition_variable cv_;
    Frame latest_;
    std::atomic<FrameRecorder*> recorder_{nullptr};
    std::atomic<double> fps_{0.0};
    std::string backend_;
    cv::Size size_;
    double reported_fps_ = 0.0;
};

// -----------------------------------------------------------------------------
// Датчик движения: разница с медленно обновляемым фоном на картинке 160×120.
// -----------------------------------------------------------------------------

class MotionGate {
public:
    explicit MotionGate(const PipelineConfig& cfg) : cfg_(cfg) {}

    // Возвращает true, если нейросети надо запускать.
    bool update(const cv::Mat& frame, int64_t t_ms) {
        cv::resize(frame, small_, cv::Size(160, 120), 0, 0, cv::INTER_AREA);
        cv::cvtColor(small_, gray_, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray_, gray_, cv::Size(3, 3), 0);

        if (bg_.empty()) {
            gray_.convertTo(bg_, CV_32F);
            mask_ = cv::Mat::zeros(gray_.size(), CV_8U);
            percent_ = 100.0;
        } else {
            bg_.convertTo(bg8_, CV_8U);
            cv::absdiff(gray_, bg8_, diff_);
            cv::threshold(diff_, mask_, cfg_.pixel_diff, 255, cv::THRESH_BINARY);
            cv::accumulateWeighted(gray_, bg_, 0.35);
            percent_ = 100.0 * cv::countNonZero(mask_) / static_cast<double>(mask_.total());
        }
        if (percent_ >= cfg_.motion_area_percent) awake_until_ = t_ms + cfg_.grace_ms;
        return t_ms < awake_until_;
    }

    // Рука найдена — не засыпаем, даже если она стоит неподвижно (статичный жест).
    void keepAwake(int64_t t_ms) { awake_until_ = std::max(awake_until_, t_ms + cfg_.grace_ms); }

    double percent() const { return percent_; }
    const cv::Mat& mask() const { return mask_; }

private:
    const PipelineConfig& cfg_;
    cv::Mat small_, gray_, bg_, bg8_, diff_, mask_;
    double percent_ = 0.0;
    int64_t awake_until_ = 0;
};

// -----------------------------------------------------------------------------
// Подготовка входа нейросети одним вызовом blobFromImage:
// ресайз + BGR→RGB + (x/255 − mean), затем деление на std прямо в блобе.
// -----------------------------------------------------------------------------

void makeBlob(const cv::Mat& img, cv::Size size, const cv::Scalar& mean, const cv::Scalar& stdv, bool rgb,
              cv::Mat& blob) {
    cv::dnn::blobFromImage(img, blob, 1.0 / 255.0, size, mean * 255.0, rgb, false, CV_32F);
    if (stdv == cv::Scalar(1, 1, 1, 0) || stdv == cv::Scalar(1, 1, 1, 1)) return;
    const size_t area = static_cast<size_t>(blob.size[2]) * blob.size[3];
    float* p = blob.ptr<float>();
    for (int c = 0; c < 3; ++c) {
        const float k = static_cast<float>(1.0 / stdv[c]);
        float* ch = p + c * area;
        for (size_t i = 0; i < area; ++i) ch[i] *= k;
    }
}

// Загрузка ONNX с понятной ошибкой вместо падения.
bool loadNet(const std::string& path, const char* tag, cv::dnn::Net& net, std::vector<std::string>& out_names) {
    if (path.empty()) return false;
    if (!std::filesystem::exists(path)) {
        std::cerr << tag << " Файл не найден: " << path << "\n";
        return false;
    }
    try {
        net = cv::dnn::readNetFromONNX(path);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        out_names = net.getUnconnectedOutLayersNames();
    } catch (const cv::Exception& e) {
        std::cerr << tag << " OpenCV " << CV_VERSION << " не смог загрузить " << path << ".\n"
                  << "     Обычно это значит, что внутри модели есть операции, которых нет в cv::dnn\n"
                  << "     (часто — встроенный порог/NMS). Попроси экспорт без постобработки.\n"
                  << "     Текст ошибки: " << e.what() << "\n";
        return false;
    }
    std::cout << tag << " Загружен " << path << " (выходы:";
    for (const auto& n : out_names) std::cout << " " << n;
    std::cout << ")\n";
    return true;
}

// -----------------------------------------------------------------------------
// Детектор руки (ONNX). Форматы выхода (detector.output_format):
//   "xyxy_score"   — один выход [1, N, K≥5]: x1, y1, x2, y2, score[, class]  (YOLOv10)
//   "yolov8"       — один выход [1, 4+C, N]: cx, cy, w, h, score_1..score_C
//   "boxes_scores" — два выхода: boxes [1, N, 4] (x1, y1, x2, y2) и scores [1, N, C]  (SSD)
// Координаты — в пикселях входа модели или в долях 0..1 (detector.normalized).
// Порог и NMS делаем сами — в модели их быть не должно.
// -----------------------------------------------------------------------------

class HandDetector {
public:
    explicit HandDetector(const PipelineConfig& cfg) : cfg_(cfg) {}

    bool load() {
        loaded_ = loadNet(cfg_.detector_path, "[DET]", net_, out_names_);
        return loaded_;
    }
    bool loaded() const { return loaded_; }

    std::optional<cv::Rect> detect(const cv::Mat& bgr, const std::optional<cv::Rect>& prev) {
        // 1) Препроцессинг: letterbox (без искажения пропорций) или растяжение
        float r = 1.0f, sx = 1.0f, sy = 1.0f;
        int pad_x = 0, pad_y = 0;
        if (cfg_.det_letterbox) {
            r = std::min(static_cast<float>(cfg_.det_size.width) / bgr.cols,
                         static_cast<float>(cfg_.det_size.height) / bgr.rows);
            const int nw = cvRound(bgr.cols * r), nh = cvRound(bgr.rows * r);
            pad_x = (cfg_.det_size.width - nw) / 2;
            pad_y = (cfg_.det_size.height - nh) / 2;
            if (lb_.size() != cfg_.det_size) lb_.create(cfg_.det_size, CV_8UC3);
            lb_.setTo(cv::Scalar(114, 114, 114));
            cv::Mat dst = lb_(cv::Rect(pad_x, pad_y, nw, nh));
            cv::resize(bgr, dst, dst.size(), 0, 0, cv::INTER_LINEAR);
            makeBlob(lb_, cv::Size(), cfg_.det_mean, cfg_.det_std, cfg_.det_rgb, blob_);
        } else {
            sx = static_cast<float>(bgr.cols) / cfg_.det_size.width;
            sy = static_cast<float>(bgr.rows) / cfg_.det_size.height;
            makeBlob(bgr, cfg_.det_size, cfg_.det_mean, cfg_.det_std, cfg_.det_rgb, blob_);
        }

        // 2) Запуск. Просим ВСЕ выходы сразу: новый движок OpenCV 5 иначе падает.
        net_.setInput(blob_);
        net_.forward(outs_, out_names_);

        // 3) Разбор выхода → боксы в пикселях кадра
        boxes_.clear();
        scores_.clear();
        const float in_w = static_cast<float>(cfg_.det_size.width), in_h = static_cast<float>(cfg_.det_size.height);
        auto addBox = [&](float x1, float y1, float x2, float y2, float score) {
            if (cfg_.det_normalized) { x1 *= in_w; x2 *= in_w; y1 *= in_h; y2 *= in_h; }
            if (cfg_.det_letterbox) {
                x1 = (x1 - pad_x) / r; x2 = (x2 - pad_x) / r;
                y1 = (y1 - pad_y) / r; y2 = (y2 - pad_y) / r;
            } else {
                x1 *= sx; x2 *= sx; y1 *= sy; y2 *= sy;
            }
            cv::Rect b(cv::Point(cvRound(x1), cvRound(y1)), cv::Point(cvRound(x2), cvRound(y2)));
            b &= cv::Rect(0, 0, bgr.cols, bgr.rows);
            if (b.area() > 0) {
                boxes_.push_back(b);
                scores_.push_back(score);
            }
        };

        if (cfg_.det_format == "boxes_scores") {
            const cv::Mat* B = output(cfg_.det_boxes_output);
            const cv::Mat* S = output(cfg_.det_scores_output);
            if (!B || !S) return badNames();
            const size_t n = B->total() / 4;
            if (n == 0 || S->total() % n != 0) return badShape(*S);
            const size_t c = S->total() / n;
            const size_t c0 = (cfg_.det_background_class && c > 1) ? 1 : 0;
            const float* b = B->ptr<float>();
            const float* s = S->ptr<float>();
            for (size_t i = 0; i < n; ++i) {
                float best = 0.0f;
                for (size_t k = c0; k < c; ++k) best = std::max(best, s[i * c + k]);
                if (best >= cfg_.det_conf) addBox(b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3], best);
            }
        } else if (cfg_.det_format == "yolov8") {
            const cv::Mat& out = outs_[0];
            if (out.dims != 3 || out.size[1] < 5) return badShape(out);
            const int feats = out.size[1], n = out.size[2];
            const float* d = out.ptr<float>();
            for (int i = 0; i < n; ++i) {  // данные лежат «по столбцам»
                float best = 0.0f;
                for (int c = 4; c < feats; ++c) best = std::max(best, d[c * n + i]);
                if (best < cfg_.det_conf) continue;
                const float cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
                addBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best);
            }
        } else {  // "xyxy_score": [1, N, K] или [N, K]
            const cv::Mat& out = outs_[0];
            int n = 0, k = 0;
            if (out.dims == 3) { n = out.size[1]; k = out.size[2]; }
            else if (out.dims == 2) { n = out.size[0]; k = out.size[1]; }
            if (k < 5) return badShape(out);
            const float* d = out.ptr<float>();
            for (int i = 0; i < n; ++i) {
                const float* row = d + static_cast<size_t>(i) * k;
                if (row[4] >= cfg_.det_conf) addBox(row[0], row[1], row[2], row[3], row[4]);
            }
        }
        if (boxes_.empty()) return std::nullopt;

        cv::dnn::NMSBoxes(boxes_, scores_, cfg_.det_conf, cfg_.det_nms, keep_);
        if (keep_.empty()) return std::nullopt;

        // 4) Выбор руки: самая уверенная, но если рядом с прошлой рукой есть почти
        //    такая же уверенная — берём её, чтобы бокс не прыгал между двумя руками.
        int best = keep_[0];
        for (int i : keep_) if (scores_[i] > scores_[best]) best = i;
        if (prev) {
            float best_iou = 0.1f;
            int near = -1;
            for (int i : keep_) {
                const float iou = iou_(boxes_[i], *prev);
                if (iou > best_iou && scores_[i] >= 0.8f * scores_[best]) { best_iou = iou; near = i; }
            }
            if (near >= 0) best = near;
        }
        return boxes_[best];
    }

private:
    const cv::Mat* output(const std::string& name) const {
        for (size_t i = 0; i < out_names_.size(); ++i)
            if (out_names_[i] == name) return &outs_[i];
        return nullptr;
    }

    static float iou_(const cv::Rect& a, const cv::Rect& b) {
        const int inter = (a & b).area();
        const int uni = a.area() + b.area() - inter;
        return uni > 0 ? static_cast<float>(inter) / uni : 0.0f;
    }

    std::optional<cv::Rect> badNames() {
        if (!warned_) {
            std::cerr << "[DET] В модели нет выходов \"" << cfg_.det_boxes_output << "\" / \""
                      << cfg_.det_scores_output << "\". Есть:";
            for (const auto& n : out_names_) std::cerr << " " << n;
            std::cerr << ". Поправь boxes_output/scores_output в config.json.\n";
            warned_ = true;
        }
        return std::nullopt;
    }

    std::optional<cv::Rect> badShape(const cv::Mat& out) {
        if (!warned_) {
            std::cerr << "[DET] Неожиданная форма выхода (dims=" << out.dims << ", size=";
            for (int i = 0; i < out.dims; ++i) std::cerr << out.size[i] << (i + 1 < out.dims ? "x" : "");
            std::cerr << "). Проверь detector.output_format в config.json.\n";
            warned_ = true;
        }
        return std::nullopt;
    }

    const PipelineConfig& cfg_;
    cv::dnn::Net net_;
    std::vector<std::string> out_names_;
    std::vector<cv::Mat> outs_;
    bool loaded_ = false, warned_ = false;
    cv::Mat lb_, blob_;
    std::vector<cv::Rect> boxes_;
    std::vector<float> scores_;
    std::vector<int> keep_;
};

// -----------------------------------------------------------------------------
// Классификатор кропа руки (ONNX). roi — кусок кадра без копирования.
// -----------------------------------------------------------------------------

class GestureClassifier {
public:
    explicit GestureClassifier(const PipelineConfig& cfg) : cfg_(cfg) {}

    bool load() {
        loaded_ = loadNet(cfg_.classifier_path, "[CLS]", net_, out_names_);
        return loaded_;
    }
    bool loaded() const { return loaded_; }

    // Возвращает вероятности по cfg_.classes (виртуальный no_gesture, если он есть, = 0).
    void classify(const cv::Mat& roi, std::vector<float>& probs) {
        probs.assign(cfg_.classes.size(), 0.0f);
        makeBlob(roi, cfg_.cls_size, cfg_.cls_mean, cfg_.cls_std, cfg_.cls_rgb, blob_);
        net_.setInput(blob_);
        net_.forward(outs_, out_names_);
        const cv::Mat& out = outs_[0];
        const float* o = out.ptr<float>();

        if (out.total() != cfg_.model_classes && !warned_) {
            std::cerr << "[CLS] Модель выдаёт " << out.total() << " чисел, а в конфиге " << cfg_.model_classes
                      << " классов. Проверь classes в config.json.\n";
            warned_ = true;
        }
        const size_t n = std::min(cfg_.model_classes, static_cast<size_t>(out.total()));
        if (cfg_.cls_output_logits) {
            const float t = cfg_.temperature > 0.0f ? cfg_.temperature : 1.0f;
            const float mx = *std::max_element(o, o + n);
            float sum = 0.0f;
            for (size_t i = 0; i < n; ++i) { probs[i] = std::exp((o[i] - mx) / t); sum += probs[i]; }
            for (size_t i = 0; i < n; ++i) probs[i] /= sum;
        } else {
            for (size_t i = 0; i < n; ++i) probs[i] = o[i];
        }
    }

private:
    const PipelineConfig& cfg_;
    cv::dnn::Net net_;
    std::vector<std::string> out_names_;
    std::vector<cv::Mat> outs_;
    bool loaded_ = false, warned_ = false;
    cv::Mat blob_;
};

// -----------------------------------------------------------------------------
// Постобработка: EMA → пороги по классам → удержание (только неподвижная рука) →
// пауза → «отпусти, потом снова». Свайпы: поза + траектория с допуском провалов.
// -----------------------------------------------------------------------------

struct GestureEvent {
    std::string gesture = "no_gesture";
    float confidence = 0.0f;
    int64_t t_ms = 0;
    cv::Rect bbox;
    bool triggered = false;
};

class PostProcessor {
public:
    explicit PostProcessor(const PipelineConfig& cfg) : cfg_(cfg), ema_(cfg.classes.size(), 0.0f) {
        ema_[cfg.none_idx] = 1.0f;
    }

    // fresh_box = бокс от детектора на ЭТОМ кадре (а не взятый с прошлого).
    GestureEvent update(const std::vector<float>& probs, const std::optional<cv::Rect>& box, bool fresh_box,
                        int64_t t) {
        // 1) Сглаживание и выбор класса
        size_t best = 0;
        for (size_t i = 0; i < ema_.size(); ++i) {
            ema_[i] = cfg_.ema_alpha * probs[i] + (1.0f - cfg_.ema_alpha) * ema_[i];
            if (ema_[i] > ema_[best]) best = i;
        }
        GestureEvent ev;
        ev.t_ms = t;
        ev.bbox = box.value_or(cv::Rect());
        ev.confidence = ema_[best];
        ev.gesture = cfg_.classes[best];
        if (ev.confidence < cfg_.thresholdFor(ev.gesture)) ev.gesture = "no_gesture";
        const std::string& label = ev.gesture;

        // 2) «Отпусти, потом снова»: заблокированный жест освобождается,
        //    когда его не видно release_ms подряд.
        if (!locked_.empty()) {
            if (label == locked_) release_start_ = -1;
            else if (release_start_ < 0) release_start_ = t;
            else if (t - release_start_ >= cfg_.release_ms) locked_.clear();
        }

        // 3) Пауза после срабатывания
        if (t - last_trigger_ < cfg_.cooldown_ms) {
            trajectory_.clear();
            return ev;
        }

        // 4) Свайп
        if (label == cfg_.swipe_pose && box) {
            last_pose_t_ = t;
            if (fresh_box) {
                const cv::Point2f c(box->x + box->width * 0.5f, box->y + box->height * 0.5f);
                trajectory_.push_back({c, static_cast<float>(std::max(box->width, box->height)), t});
            }
        } else if (t - last_pose_t_ > cfg_.swipe_gap_ms) {
            trajectory_.clear();
        }
        while (!trajectory_.empty() && t - trajectory_.front().t > cfg_.swipe_max_ms) trajectory_.pop_front();

        if (trajectory_.size() >= 3) {
            const auto& s = trajectory_.front();
            const auto& e = trajectory_.back();
            if (e.t - s.t >= cfg_.swipe_min_ms) {
                const float dx = e.c.x - s.c.x, dy = e.c.y - s.c.y;
                if (std::hypot(dx, dy) >= s.size * cfg_.swipe_min_dist_ratio) {
                    const char* dir = nullptr;
                    if (std::abs(dx) >= cfg_.swipe_dir_ratio * std::abs(dy)) dir = dx > 0 ? "SWIPE_RIGHT" : "SWIPE_LEFT";
                    else if (std::abs(dy) >= cfg_.swipe_dir_ratio * std::abs(dx)) dir = dy > 0 ? "SWIPE_DOWN" : "SWIPE_UP";
                    if (dir) {  // диагональ — не срабатываем, ждём, пока направление станет ясным
                        ev.gesture = dir;
                        fire(ev, t);
                        locked_ = cfg_.swipe_pose;  // чтобы сразу после свайпа не сработала статичная поза
                        release_start_ = -1;
                        return ev;
                    }
                }
            }
        }

        // 5) Статичный жест
        if (label == "no_gesture" || label == locked_) {
            candidate_.clear();
            return ev;
        }
        const cv::Point2f center = box ? cv::Point2f(box->x + box->width * 0.5f, box->y + box->height * 0.5f)
                                       : cv::Point2f(-1, -1);
        const float hand = box ? static_cast<float>(std::max(box->width, box->height)) : 0.0f;

        if (label != candidate_) {
            candidate_ = label;
            candidate_t_ = t;
            candidate_c_ = center;
            return ev;
        }
        // Рука едет (например, начало свайпа) — таймер удержания начинаем заново.
        if (box && hand > 0 && cv::norm(center - candidate_c_) > cfg_.still_ratio * hand) {
            candidate_t_ = t;
            candidate_c_ = center;
            return ev;
        }
        if (t - candidate_t_ >= cfg_.hold_ms) {
            fire(ev, t);
            locked_ = label;
            release_start_ = -1;
        }
        return ev;
    }

private:
    struct TrackPoint { cv::Point2f c; float size; int64_t t; };

    void fire(GestureEvent& ev, int64_t t) {
        ev.triggered = true;
        last_trigger_ = t;
        trajectory_.clear();
        candidate_.clear();
    }

    const PipelineConfig& cfg_;
    std::vector<float> ema_;
    std::deque<TrackPoint> trajectory_;
    int64_t last_pose_t_ = -1000000;
    int64_t last_trigger_ = -1000000;
    std::string candidate_;
    int64_t candidate_t_ = 0;
    cv::Point2f candidate_c_;
    std::string locked_;
    int64_t release_start_ = -1;
};

// -----------------------------------------------------------------------------
// Движок: собирает всё вместе и меряет время каждого этапа.
// -----------------------------------------------------------------------------

struct StageTimes {
    double motion = 0, det = 0, cls = 0, post = 0, total = 0;
    bool det_ran = false, cls_ran = false, awake = false;
    double motion_pct = 0;
};

class GestureEngine {
public:
    explicit GestureEngine(const PipelineConfig& cfg)
        : cfg_(cfg), motion_(cfg), det_(cfg), cls_(cfg), post_(cfg) {
        det_.load();
        cls_.load();
        if (!det_.loaded()) std::cout << "[ENG] Детектора нет — тестовый режим: бокс по движению.\n";
        if (!cls_.loaded()) std::cout << "[ENG] Классификатора нет — всегда no_gesture.\n";
        probs_.assign(cfg.classes.size(), 0.0f);
    }

    // raw — кадр камеры (только чтение). Нейросети работают на НЕотражённом кадре —
    // таком же, как в записях для обучения. Отражаются только экран и координаты бокса
    // (чтобы «влево» для свайпа было влевом с точки зрения пользователя).
    GestureEvent process(const cv::Mat& raw, int64_t t, StageTimes& st) {
        const auto t_all = Clock::now();
        st = StageTimes{};
        raw_ = raw;  // без копирования

        auto t0 = Clock::now();
        st.awake = motion_.update(raw, t);
        st.motion_pct = motion_.percent();
        st.motion = elapsedMs(t0);

        std::fill(probs_.begin(), probs_.end(), 0.0f);
        probs_[cfg_.none_idx] = 1.0f;
        std::optional<cv::Rect> box;
        bool fresh = false;

        if (st.awake) {
            // Детектор не на каждом кадре: пока рука найдена — раз в det_interval кадров,
            // пока руки нет — раз в search_interval кадров.
            const int every = last_box_ ? cfg_.det_interval : cfg_.search_interval;
            const bool need_det = (frame_idx_ % every == 0);
            if (need_det) {
                t0 = Clock::now();
                last_box_ = det_.loaded() ? det_.detect(raw, last_box_) : mockDetect(raw.size());
                st.det = elapsedMs(t0);
                st.det_ran = true;
                fresh = true;
            }
            box = last_box_;

            if (box) {
                motion_.keepAwake(t);
                if (cls_.loaded()) {
                    t0 = Clock::now();
                    const cv::Rect crop = expandClamp(*box, raw.size(), cfg_.bbox_expand, cfg_.square_crop);
                    if (crop.area() > 0) {
                        cls_.classify(raw(crop), probs_);  // ROI — без копирования пикселей
                        st.cls_ran = true;
                    }
                    st.cls = elapsedMs(t0);
                }
            }
        } else {
            last_box_.reset();
        }
        ++frame_idx_;

        // Бокс в координатах экрана (с учётом отражения)
        if (box && cfg_.mirror) box->x = raw.cols - box->x - box->width;

        t0 = Clock::now();
        GestureEvent ev = post_.update(probs_, box, fresh, t);
        st.post = elapsedMs(t0);
        st.total = elapsedMs(t_all);
        return ev;
    }

    // Картинка для окна. Вызывать только когда окно нужно — это лишняя копия кадра.
    cv::Mat& renderFrame() {
        if (cfg_.mirror) cv::flip(raw_, display_, 1);
        else raw_.copyTo(display_);
        return display_;
    }

    const std::vector<float>& probs() const { return probs_; }

private:
    static cv::Rect expandClamp(const cv::Rect& r, const cv::Size& sz, float k, bool square) {
        const float cx = r.x + r.width * 0.5f, cy = r.y + r.height * 0.5f;
        float w = r.width * k, h = r.height * k;
        if (square) w = h = std::max(w, h);
        cv::Rect out(cvRound(cx - w / 2), cvRound(cy - h / 2), cvRound(w), cvRound(h));
        return out & cv::Rect(0, 0, sz.width, sz.height);  // пустой, если целиком вне кадра
    }

    // Без модели: самый большой участок движения — чтобы проверять всё остальное.
    std::optional<cv::Rect> mockDetect(const cv::Size& frame_size) {
        const cv::Mat& m = motion_.mask();
        if (m.empty()) return std::nullopt;
        mask_copy_ = m.clone();  // findContours в старых OpenCV портит вход
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask_copy_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        double best_area = 15.0;
        const std::vector<cv::Point>* best = nullptr;
        for (const auto& c : contours) {
            const double a = cv::contourArea(c);
            if (a > best_area) { best_area = a; best = &c; }
        }
        if (!best) return std::nullopt;
        const cv::Rect b = cv::boundingRect(*best);
        const float sx = static_cast<float>(frame_size.width) / m.cols;
        const float sy = static_cast<float>(frame_size.height) / m.rows;
        return cv::Rect(cvRound(b.x * sx), cvRound(b.y * sy), cvRound(b.width * sx), cvRound(b.height * sy));
    }

    const PipelineConfig& cfg_;
    MotionGate motion_;
    HandDetector det_;
    GestureClassifier cls_;
    PostProcessor post_;
    cv::Mat raw_, display_, mask_copy_;
    std::vector<float> probs_;
    std::optional<cv::Rect> last_box_;
    uint64_t frame_idx_ = 0;
};

// -----------------------------------------------------------------------------
// Действия на ПК (macOS). Карта «жест → действие» — из config.json.
// -----------------------------------------------------------------------------

class ActionExecutor {
public:
    explicit ActionExecutor(const PipelineConfig& cfg) : cfg_(cfg) {}

    void setEnabled(bool on) {
        enabled_ = on;
#ifdef __APPLE__
        if (on && !AXIsProcessTrusted()) {
            std::cerr << "[ACT] Нет разрешения «Универсальный доступ». Системные настройки → "
                         "Конфиденциальность и безопасность → Универсальный доступ → добавь терминал/программу.\n";
        }
#endif
    }
    bool enabled() const { return enabled_; }

    void execute(const GestureEvent& ev) const {
        if (!enabled_ || !ev.triggered) return;
        auto it = cfg_.actions.find(ev.gesture);
        if (it == cfg_.actions.end()) return;
        const std::string& a = it->second;
#ifdef __APPLE__
        static const std::map<std::string, CGKeyCode> keys = {
            {"key:left", 0x7B}, {"key:right", 0x7C}, {"key:down", 0x7D}, {"key:up", 0x7E}, {"key:space", 0x31}};
        auto k = keys.find(a);
        if (k != keys.end()) pressKey(k->second);
        else std::cerr << "[ACT] Действие пока не поддерживается: " << a << "\n";
#else
        std::cout << "[ACT] (не macOS) " << ev.gesture << " -> " << a << "\n";
#endif
    }

private:
#ifdef __APPLE__
    static void pressKey(CGKeyCode code) {
        CGEventSourceRef src = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        CGEventRef down = CGEventCreateKeyboardEvent(src, code, true);
        CGEventRef up = CGEventCreateKeyboardEvent(src, code, false);
        CGEventPost(kCGHIDEventTap, down);
        CGEventPost(kCGHIDEventTap, up);
        CFRelease(down);
        CFRelease(up);
        if (src) CFRelease(src);
    }
#endif
    const PipelineConfig& cfg_;
    bool enabled_ = false;
};

// -----------------------------------------------------------------------------
// Бенчмарк: CSV по каждому кадру + сводка (медиана и p95) при остановке.
// -----------------------------------------------------------------------------

class BenchmarkLogger {
public:
    ~BenchmarkLogger() { if (active_) toggle(); }

    void toggle() {
        if (active_) {
            file_.close();
            active_ = false;
            summary();
            return;
        }
        std::filesystem::create_directories("benchmarks");
        const std::string path = "benchmarks/bench_" + wallTimeStamp() + ".csv";
        file_.open(path);
        if (!file_.is_open()) return;
        file_ << "t_ms,frame_id,gesture,confidence,triggered,cam_fps,loop_fps,total_ms,motion_ms,"
                 "det_ms,cls_ms,post_ms,det_ran,cls_ran,awake,motion_pct,x,y,w,h\n";
        total_.clear(); det_.clear(); cls_.clear();
        awake_frames_ = frames_ = 0;
        active_ = true;
        std::cout << "[BENCH] Пишу в " << path << "\n";
    }

    void log(const GestureEvent& ev, uint64_t id, double cam_fps, double loop_fps, const StageTimes& s) {
        if (!active_) return;
        file_ << ev.t_ms << "," << id << "," << ev.gesture << "," << std::fixed << std::setprecision(4)
              << ev.confidence << "," << ev.triggered << "," << std::setprecision(1) << cam_fps << ","
              << loop_fps << "," << std::setprecision(3) << s.total << "," << s.motion << ","
              << s.det << "," << s.cls << "," << s.post << "," << s.det_ran << "," << s.cls_ran << ","
              << s.awake << "," << std::setprecision(2) << s.motion_pct << "," << ev.bbox.x << "," << ev.bbox.y
              << "," << ev.bbox.width << "," << ev.bbox.height << "\n";
        total_.push_back(s.total);
        if (s.det_ran) det_.push_back(s.det);
        if (s.cls_ran) cls_.push_back(s.cls);
        ++frames_;
        awake_frames_ += s.awake;
    }

    bool active() const { return active_; }

    void summary() const {
        if (total_.empty()) return;
        auto line = [](const char* name, const std::vector<double>& v) {
            if (v.empty()) return;
            double mean = 0;
            for (double x : v) mean += x;
            mean /= v.size();
            std::cout << "  " << name << ": " << std::fixed << std::setprecision(2) << "среднее " << mean
                      << " мс, медиана " << percentile(v, 0.5) << " мс, p95 " << percentile(v, 0.95) << " мс  ("
                      << v.size() << " раз)\n";
        };
        std::cout << "[BENCH] Сводка за " << frames_ << " кадров:\n";
        line("весь кадр", total_);
        line("детектор", det_);
        line("классификатор", cls_);
        const double med = percentile(total_, 0.5);
        std::cout << "  AWAKE: " << std::setprecision(1) << 100.0 * awake_frames_ / frames_ << "% кадров\n"
                  << "  Обработка выдержит ~" << std::setprecision(0) << (med > 0 ? 1000.0 / med : 0)
                  << " FPS (если камера даст столько)\n";
    }

private:
    std::ofstream file_;
    bool active_ = false;
    std::vector<double> total_, det_, cls_;
    int64_t frames_ = 0, awake_frames_ = 0;
};

// -----------------------------------------------------------------------------
// Отрисовка
// -----------------------------------------------------------------------------

void drawOverlay(cv::Mat& img, const GestureEvent& ev, const StageTimes& st, double cam_fps, double loop_fps,
                 const FrameRecorder& rec, const BenchmarkLogger& bench, const ActionExecutor& act,
                 const std::string& prompt = "") {
    if (ev.bbox.area() > 0) {
        cv::rectangle(img, ev.bbox, ev.triggered ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 180, 0), 2);
    }
    cv::rectangle(img, cv::Point(0, 0), cv::Point(img.cols, 58), cv::Scalar(20, 20, 20), cv::FILLED);
    const double cap = st.total > 0 ? 1000.0 / st.total : 0;
    const std::string l1 = cv::format("CAM %.0f fps | LOOP %.0f fps | %.1f ms (~%.0f fps) | %s %.2f | %s",
                                      cam_fps, loop_fps, st.total, cap, ev.gesture.c_str(), ev.confidence,
                                      st.awake ? "AWAKE" : "SLEEP");
    const std::string rec_state =
        rec.active() ? cv::format("ON %lld [%s]", static_cast<long long>(rec.written()), rec.label().c_str()) : "off";
    const std::string l2 = cv::format("[R] Rec %s  [Space] gesture  [T] Bench %s  [A] Control %s  [Q] Quit",
                                      rec_state.c_str(), bench.active() ? "ON" : "off", act.enabled() ? "ON" : "off");
    cv::putText(img, l1, {10, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                st.awake ? cv::Scalar(0, 255, 0) : cv::Scalar(170, 170, 170), 1, cv::LINE_AA);
    cv::putText(img, l2, {10, 46}, cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
    if (rec.active()) cv::circle(img, {img.cols - 20, 29}, 9, cv::Scalar(0, 0, 255), cv::FILLED);

    // Подсказка протокола записи — крупно внизу кадра
    if (!prompt.empty()) {
        const double scale = img.cols >= 1000 ? 1.4 : 0.9;
        int base = 0;
        const cv::Size ts = cv::getTextSize(prompt, cv::FONT_HERSHEY_SIMPLEX, scale, 2, &base);
        const int y0 = img.rows - ts.height - 30;
        cv::rectangle(img, cv::Point(0, y0 - 15), cv::Point(img.cols, img.rows), cv::Scalar(20, 20, 20), cv::FILLED);
        cv::putText(img, prompt, {std::max(10, (img.cols - ts.width) / 2), y0 + ts.height}, cv::FONT_HERSHEY_SIMPLEX,
                    scale, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    }
}

}  // namespace proj_ai

// =============================================================================

int main(int argc, char** argv) {
    using namespace proj_ai;

    std::string config_path = "config.json";
    std::string video_path;
    bool headless = false, bench_on_start = false;
    double record_seconds = 0.0;  // > 0 — записать N секунд сразу после старта и выйти
    RecordMeta meta;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--config") config_path = next();
        else if (a == "--video") video_path = next();
        else if (a == "--headless") headless = true;
        else if (a == "--bench") bench_on_start = true;
        else if (a == "--person") meta.person = next();
        else if (a == "--session") meta.session = next();
        else if (a == "--gesture") meta.gesture = next();
        else if (a == "--protocol") meta.protocol = next();
        else if (a == "--purpose") meta.purpose = next();
        else if (a == "--consent") meta.consent = true;
        else if (a == "--hand") meta.hand = next();
        else if (a == "--light") meta.light = next();
        else if (a == "--room") meta.room = next();
        else if (a == "--record-seconds") record_seconds = std::atof(next().c_str());
        else std::cerr << "Неизвестный аргумент: " << a << "\n";
    }

    PipelineConfig cfg;
    loadConfig(config_path, cfg);
    if (cfg.num_threads > 0) cv::setNumThreads(cfg.num_threads);

    GestureEngine engine(cfg);
    ActionExecutor actions(cfg);
    BenchmarkLogger bench;
    FrameRecorder recorder;
    if (bench_on_start) bench.toggle();

    // ---- Режим «видео вместо камеры»: каждый кадр, время — из _frames.csv (если есть) ----
    if (!video_path.empty()) {
        cv::VideoCapture vid(video_path);
        if (!vid.isOpened()) {
            std::cerr << "[VID] Не открылся " << video_path << "\n";
            return 1;
        }
        double fps = vid.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30.0;
        const std::vector<int64_t> times = loadFrameTimes(video_path);
        if (!times.empty())
            std::cout << "[VID] Время кадров — из _frames.csv (" << times.size() << " кадров), как при записи.\n";
        else
            std::cout << "[VID] _frames.csv не найден — время по номеру кадра (" << fps << " FPS).\n";
        std::filesystem::create_directories("events");
        const std::string ev_path = "events/" + std::filesystem::path(video_path).stem().string() + "_events.csv";
        std::ofstream evf(ev_path);
        evf << "frame,t_ms,gesture,confidence,x,y,w,h\n";

        cv::Mat img;
        uint64_t idx = 0;
        StageTimes st;
        const auto t_start = Clock::now();
        while (vid.read(img)) {
            const int64_t t = idx < times.size() ? times[idx]
                                                 : static_cast<int64_t>(std::llround(idx * 1000.0 / fps));
            GestureEvent ev = engine.process(img, t, st);
            bench.log(ev, idx, fps, 0, st);
            if (ev.triggered) {
                evf << idx << "," << t << "," << ev.gesture << "," << ev.confidence << "," << ev.bbox.x << ","
                    << ev.bbox.y << "," << ev.bbox.width << "," << ev.bbox.height << "\n";
                std::cout << "[EVENT] " << t << " мс  " << ev.gesture << "\n";
            }
            if (!headless) {
                cv::Mat& view = engine.renderFrame();
                drawOverlay(view, ev, st, fps, fps, recorder, bench, actions);
                cv::imshow("Projection_AI", view);
                const int key = cv::waitKey(1);
                if (key == 'q' || key == 27) break;
            }
            ++idx;
        }
        if (!times.empty() && times.size() != idx)
            std::cerr << "[VID] ВНИМАНИЕ: в видео " << idx << " кадров, а в _frames.csv " << times.size() << ".\n";
        const double sec = elapsedMs(t_start) / 1000.0;
        std::cout << "[VID] " << idx << " кадров за " << std::fixed << std::setprecision(2) << sec << " с ("
                  << std::setprecision(0) << idx / std::max(sec, 1e-9) << " FPS). События: " << ev_path << "\n";
        if (bench.active()) bench.toggle();
        return 0;
    }

    // ---- Режим камеры ----
    // Протокол или --record-seconds: запись начинается сама, а метаданные проверяем сразу,
    // чтобы не ждать камеру ради ошибки в флагах.
    const bool auto_record = !meta.protocol.empty() || record_seconds > 0;
    if (auto_record) {
        if (std::string err = validateMeta(meta, cfg); !err.empty()) {
            std::cerr << "[REC] Запись не начата: " << err << "\n";
            return 2;
        }
    }
    RecordingProtocol protocol;
    if (!meta.protocol.empty()) {
        protocol.build(expandProtocol(meta.protocol, cfg), cfg);
        std::cout << "[REC] Протокол: " << meta.protocol << " — примерно " << std::fixed << std::setprecision(0)
                  << protocol.totalSec() << " с\n";
    }

    AsyncCamera camera;
    if (!camera.open(cfg)) {
        std::cerr << "[CAM] Камера недоступна. На macOS дай терминалу доступ к камере.\n";
        return 1;
    }
    camera.setRecorder(&recorder);

    std::cout << "=== Projection_AI runtime " << kAppVersion << " ===\n"
              << "  [R] запись  [Space] начало/конец жеста (ручная запись)  [T] бенчмарк  "
              << "[A] управление ПК  [Q/ESC] выход\n";

    // Метка, с которой начинается запись: negatives — вся запись no_gesture,
    // протокол — сначала «приготовься», ручной режим — rest, пока не нажат пробел.
    auto initialLabel = [&]() -> std::string {
        if (meta.purpose == "negatives") return "no_gesture";
        if (!meta.protocol.empty()) return kLabelIgnore;
        return kLabelRest;
    };
    auto startRecording = [&](const Frame& fr) -> bool {
        meta.camera_backend = camera.backend();
        meta.camera_size = camera.size();
        meta.camera_fps_reported = camera.reportedFps();
        meta.camera_fps_measured = camera.fps();
        // FPS для заголовка видео: заявленный драйвером, если он правдоподобен; измеренный за первую
        // секунду ещё «плавает». Точное время каждого кадра всё равно лежит в _frames.csv.
        const double rep = camera.reportedFps();
        const double nominal = (rep >= 5.0 && rep <= 240.0) ? rep : camera.fps();
        const std::string err = recorder.start(fr.image.size(), nominal, meta, cfg, initialLabel());
        if (!err.empty()) {
            std::cerr << "[REC] Запись не начата: " << err << "\n";
            return false;
        }
        if (meta.protocol.empty() && meta.purpose != "negatives")
            std::cout << "[REC] Ручная разметка: пробел — начало жеста \"" << meta.gesture
                      << "\", пробел ещё раз — конец.\n";
        return true;
    };

    Frame f;
    uint64_t last_id = 0;
    StageTimes st;
    double loop_fps = 0.0;
    auto prev_loop = Clock::now();
    int64_t rec_started_ms = -1;
    bool auto_started = false;
    int exit_code = 0;

    while (true) {
        if (!camera.waitNext(f, last_id, 100)) {
            if (!headless && (cv::waitKey(1) & 0xFF) == 'q') break;
            continue;
        }
        // Если f.id > last_id + 1 — обработка не успела за камерой и пропустила кадры.
        // В запись они всё равно попали: рекордер получает их прямо из потока камеры.
        last_id = f.id;

        const double dt = elapsedMs(prev_loop);
        prev_loop = Clock::now();
        if (dt > 0) loop_fps = loop_fps == 0 ? 1000.0 / dt : 0.1 * (1000.0 / dt) + 0.9 * loop_fps;

        // Автозапуск записи: ждём ~1 с, чтобы камера «разогрелась» и FPS успел измериться.
        if (auto_record && !auto_started && f.id >= 30) {
            auto_started = true;
            if (!startRecording(f)) { exit_code = 2; break; }
            rec_started_ms = f.t_ms;
            if (!protocol.empty()) {
                protocol.start(f.t_ms);
                std::cout << "[PROTO] " << protocol.consoleText() << "\n";
            }
        }

        // Протокол: метка кадров меняется по шагам, в конце запись останавливается.
        if (protocol.running() && protocol.update(f.t_ms)) {
            if (protocol.done()) {
                std::cout << "[PROTO] Протокол закончен.\n";
                recorder.stop();
                break;
            }
            recorder.setLabel(protocol.current().label);
            std::cout << "[PROTO] " << protocol.consoleText() << "\n";
        }
        if (record_seconds > 0 && rec_started_ms >= 0 && protocol.empty() &&
            f.t_ms - rec_started_ms >= static_cast<int64_t>(record_seconds * 1000)) {
            recorder.stop();
            break;
        }

        GestureEvent ev = engine.process(f.image, f.t_ms, st);
        actions.execute(ev);
        bench.log(ev, f.id, camera.fps(), loop_fps, st);
        if (ev.triggered) std::cout << "[EVENT] " << ev.gesture << " (" << ev.confidence << ")\n";

        if (headless) continue;
        cv::Mat& view = engine.renderFrame();
        drawOverlay(view, ev, st, camera.fps(), loop_fps, recorder, bench, actions, protocol.screenText(f.t_ms));
        cv::imshow("Projection_AI", view);

        const int key = cv::waitKey(1) & 0xFF;
        if (key == 27 || key == 'q' || key == 'Q') break;
        if (key == 'r' || key == 'R') {
            if (recorder.active()) recorder.stop();
            else if (protocol.empty()) startRecording(f);
            else std::cout << "[REC] В режиме протокола запись управляется протоколом.\n";
        } else if (key == ' ') {
            // Ручная разметка: пробел переключает «жест ↔ rest»
            if (recorder.active() && protocol.empty() && meta.purpose != "negatives") {
                const bool on = recorder.label() != meta.gesture;
                recorder.setLabel(on ? meta.gesture : kLabelRest);
                std::cout << "[REC] " << (on ? "Жест: " + meta.gesture : std::string("rest")) << "\n";
            }
        } else if (key == 't' || key == 'T') {
            bench.toggle();
        } else if (key == 'a' || key == 'A') {
            actions.setEnabled(!actions.enabled());
            std::cout << "[ACT] Управление ПК: " << (actions.enabled() ? "ВКЛ" : "выкл") << "\n";
        }
    }

    camera.setRecorder(nullptr);
    recorder.stop();
    camera.close();
    cv::destroyAllWindows();
    return exit_code;
}
