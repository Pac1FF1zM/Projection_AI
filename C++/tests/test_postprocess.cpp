// Автотесты постобработки, рекордера и протокола записи. Подключаем main.cpp целиком, переименовав его main().
// Сборка: cmake --build build --target test_postprocess && ./build/test_postprocess
#define main projection_ai_main
#include "../main.cpp"
#undef main

using namespace proj_ai;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& name, const std::string& details = "") {
    std::cout << (ok ? "  [OK]   " : "  [FAIL] ") << name << (details.empty() ? "" : "  (" + details + ")") << "\n";
    if (!ok) ++g_failed;
}

// Один «кадр» для постобработки: какая поза и где рука.
struct Step {
    std::string pose;               // "no_gesture" = руки нет / не уверены
    std::optional<cv::Rect> box;
};

// Прогоняет кадры с шагом 33 мс (30 FPS), возвращает все сработавшие события.
std::vector<std::pair<int64_t, std::string>> run(PostProcessor& pp, const PipelineConfig& cfg,
                                                 const std::vector<Step>& steps, int64_t& t) {
    std::vector<std::pair<int64_t, std::string>> events;
    for (const auto& s : steps) {
        std::vector<float> probs(cfg.classes.size(), 0.0f);
        auto it = std::find(cfg.classes.begin(), cfg.classes.end(), s.pose);
        probs[it - cfg.classes.begin()] = 1.0f;
        GestureEvent ev = pp.update(probs, s.box, true, t);
        if (ev.triggered) events.emplace_back(t, ev.gesture);
        t += 33;
    }
    return events;
}

std::vector<Step> hold(const std::string& pose, int frames, cv::Rect box = {300, 200, 100, 100}) {
    return std::vector<Step>(frames, Step{pose, box});
}

std::vector<Step> move(const std::string& pose, int frames, cv::Point from, cv::Point step) {
    std::vector<Step> v;
    for (int i = 0; i < frames; ++i) v.push_back({pose, cv::Rect(from.x + step.x * i, from.y + step.y * i, 100, 100)});
    return v;
}

std::vector<Step> concat(std::initializer_list<std::vector<Step>> parts) {
    std::vector<Step> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

std::string str(const std::vector<std::pair<int64_t, std::string>>& ev) {
    std::string s;
    for (const auto& e : ev) s += (s.empty() ? "" : ", ") + e.second + "@" + std::to_string(e.first) + "мс";
    return s.empty() ? "нет событий" : s;
}

}  // namespace

int main() {
    PipelineConfig cfg;
    cfg.ema_alpha = 1.0f;  // без сглаживания, чтобы проверять чистую логику
    finalizeClasses(cfg);

    std::cout << "Постобработка:\n";
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, hold("fist", 90), t);  // держим 3 секунды
        check(ev.size() == 1 && ev[0].second == "fist", "Держу fist 3 с → ровно одно срабатывание", str(ev));
        check(!ev.empty() && ev[0].first >= 350 && ev[0].first <= 450, "Срабатывает через ~350 мс", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, concat({hold("fist", 20), hold("no_gesture", 30), hold("fist", 20)}), t);
        check(ev.size() == 2, "fist → убрал руку → fist снова = два срабатывания", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, hold("fist", 8), t);  // 264 мс — меньше удержания
        check(ev.empty(), "Короткий fist (260 мс) не срабатывает", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        // Ладонь едет влево по экрану 0,5 с со скоростью 25 px/кадр, рука 100 px
        auto ev = run(pp, cfg, concat({hold("palm", 3, {500, 200, 100, 100}), move("palm", 15, {500, 200}, {-25, 0}),
                                      hold("no_gesture", 10)}), t);
        check(ev.size() == 1 && ev[0].second == "SWIPE_LEFT", "Свайп ладонью влево → SWIPE_LEFT и без лишнего palm",
              str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, concat({hold("palm", 3, {100, 300, 100, 100}), move("palm", 15, {100, 300}, {0, -20})}),
                      t);
        check(ev.size() == 1 && ev[0].second == "SWIPE_UP", "Свайп вверх → SWIPE_UP", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        // Посреди свайпа 2 кадра смаза (модель не уверена) — свайп не должен потеряться
        auto ev = run(pp, cfg, concat({move("palm", 6, {500, 200}, {-25, 0}),
                                      {{"no_gesture", std::nullopt}, {"no_gesture", std::nullopt}},
                                      move("palm", 8, {300, 200}, {-25, 0})}), t);
        check(ev.size() == 1 && ev[0].second == "SWIPE_LEFT", "Свайп со смазом 2 кадра всё равно срабатывает", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, move("palm", 20, {100, 100}, {15, 15}), t);  // ровно по диагонали
        check(ev.empty(), "Движение по диагонали → нет свайпа", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, move("palm", 30, {300, 200}, {2, 0}), t);  // ладонь медленно дрейфует, 1 с
        check(ev.size() <= 1 && (ev.empty() || ev[0].second == "palm"), "Медленный дрейф ладони — не свайп", str(ev));
    }
    {
        PostProcessor pp(cfg); int64_t t = 0;
        auto ev = run(pp, cfg, concat({move("palm", 15, {500, 200}, {-25, 0}), hold("palm", 30, {150, 200, 100, 100})}),
                      t);
        check(ev.size() == 1 && ev[0].second == "SWIPE_LEFT",
              "После свайпа ладонь замерла → palm не срабатывает (надо сначала убрать руку)", str(ev));
    }

    std::cout << "\nРекордер — проверка флагов:\n";
    PipelineConfig rcfg = cfg;
    rcfg.record_dir = "test_recordings";
    std::filesystem::remove_all(rcfg.record_dir);
    RecordMeta good;
    good.person = "test"; good.purpose = "train"; good.consent = true; good.gesture = "like";
    {
        RecordMeta m = good; m.consent = false;
        check(!validateMeta(m, rcfg).empty(), "Без --consent запись не начинается");
        m = good; m.purpose = "";
        check(!validateMeta(m, rcfg).empty(), "Без --purpose запись не начинается");
        m = good; m.person = "";
        check(!validateMeta(m, rcfg).empty(), "Без --person запись не начинается");
        m = good; m.gesture = "lkie";
        check(!validateMeta(m, rcfg).empty(), "Опечатка в жесте (lkie) → отказ");
        m = good; m.gesture.clear(); m.protocol = "like,SWIPE_LEFT";
        check(validateMeta(m, rcfg).empty(), "Протокол like,SWIPE_LEFT принят", validateMeta(m, rcfg));
        m.protocol = "like,SWIPE_DIAG";
        check(!validateMeta(m, rcfg).empty(), "Неизвестный свайп в протоколе → отказ");
        m = good; m.purpose = "negatives"; m.gesture = "no_gesture";
        check(validateMeta(m, rcfg).empty(), "negatives + no_gesture принято");
        m = good; m.purpose = "negatives";
        check(!validateMeta(m, rcfg).empty(), "negatives + like → отказ");
        m = good; m.consent = false;
        FrameRecorder r;
        check(!r.start(cv::Size(320, 240), 17.0, m, rcfg, kLabelRest).empty() && !r.active(),
              "При ошибке в флагах файлы записи не создаются");
        check(!std::filesystem::exists(rcfg.record_dir) || std::filesystem::is_empty(rcfg.record_dir),
              "Папка записи пуста");
    }

    // ~17 FPS с дрожанием ±15 мс, 6 секунд. На каждом кадре написано его время.
    auto feed = [](FrameRecorder& rec, bool labels, std::vector<int64_t>& times, int& like_frames) {
        cv::RNG rng(1);
        int64_t t = 1000;
        uint64_t id = 0;
        while (t < 1000 + 6000) {
            const int64_t rel = t - 1000;
            if (labels) {
                if (rel >= 2000 && rel < 4000) rec.setLabel("like");
                else if (rel >= 4000) rec.setLabel(kLabelRest);
                if (rel >= 2000 && rel < 4000) ++like_frames;
            }
            Frame f{cv::Mat(240, 320, CV_8UC3, cv::Scalar(30, 30, 30)), t, ++id};
            cv::putText(f.image, std::to_string(rel), {20, 130}, cv::FONT_HERSHEY_SIMPLEX, 1.5,
                        cv::Scalar(255, 255, 255), 3);
            rec.push(f);
            times.push_back(rel);
            t += 59 + rng.uniform(-15, 15);
        }
    };
    auto countFrames = [](const std::string& path) {
        cv::VideoCapture cap(path);
        int n = 0;
        cv::Mat m;
        while (cap.read(m)) ++n;
        return std::make_pair(n, cap.get(cv::CAP_PROP_FPS));
    };

    std::cout << "\nРекордер — запись каждого кадра (all_frames):\n";
    {
        FrameRecorder rec;
        RecordMeta m = good;
        m.person = "te\"st";  // кавычка — проверка экранирования JSON
        m.room = "room 2";     // пробел — проверка имени файла
        const std::string err = rec.start(cv::Size(320, 240), 17.0, m, rcfg, kLabelRest);
        check(err.empty(), "Запись начата", err);
        std::vector<int64_t> times;
        int like_frames = 0;
        feed(rec, true, times, like_frames);
        rec.stop();

        const std::string base = rec.basePath(), video = rec.videoPath();
        const auto [frames, fps] = countFrames(video);
        check(frames == static_cast<int>(times.size()), "Каждый кадр камеры записан ровно один раз (без повторов)",
              std::to_string(frames) + " из " + std::to_string(times.size()));
        check(std::abs(fps - 17.0) < 0.01, "FPS в заголовке = FPS камеры (17)", std::to_string(fps));
        check(rec.codec() == "MJPG" && video.size() > 4 && video.substr(video.size() - 4) == ".avi",
              "По умолчанию MJPG в .avi", rec.codec() + " " + video);
        check(loadFrameTimes(video) == times, "Время кадров в _frames.csv = время камеры");
        check(video.find("__train__like__") != std::string::npos && video.find("room-2") != std::string::npos,
              "Имя файла: поля через __, назначение и жест на месте", video);

        // Отрезки: rest → like → rest, like длится ~2 с
        std::ifstream seg(base + "_segments.csv");
        std::string line;
        std::vector<std::string> rows;
        std::getline(seg, line);
        while (std::getline(seg, line)) rows.push_back(line);
        bool like_ok = false;
        for (const auto& r : rows) {
            const auto c = splitList(r);
            if (c.size() == 7 && c[1] == "like") like_ok = std::abs(std::stoll(c[6]) - 2000) <= 120;
        }
        check(rows.size() == 3 && like_ok, "_segments.csv: rest → like (~2 с) → rest",
              std::to_string(rows.size()) + " отрезка");

        cv::FileStorage fs(base + ".json", cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
        check(fs.isOpened(), "JSON открывается");
        check(static_cast<std::string>(fs["person_id"]) == "te\"st", "Кавычка в имени человека не ломает JSON",
              static_cast<std::string>(fs["person_id"]));
        check(static_cast<int>(fs["frames_written"]) == static_cast<int>(times.size()) &&
                  static_cast<int>(fs["frames_duplicated"]) == 0,
              "В JSON: все кадры, повторов 0");
        int json_like = -1;
        for (const auto& n : fs["label_frames"])
            if (static_cast<std::string>(n["label"]) == "like") json_like = static_cast<int>(n["frames"]);
        check(json_like == like_frames, "В JSON число кадров с меткой like верное",
              std::to_string(json_like) + " / " + std::to_string(like_frames));
        check(static_cast<std::string>(fs["purpose"]) == "train" && static_cast<int>(fs["consent"]) == 1,
              "В JSON есть назначение и согласие");
    }

    std::cout << "\nРекордер — старый режим constant_fps (только для просмотра):\n";
    {
        PipelineConfig c2 = rcfg;
        c2.record_mode = "constant_fps";
        FrameRecorder rec;
        check(rec.start(cv::Size(320, 240), 17.0, good, c2, "like").empty(), "Запись начата");
        std::vector<int64_t> times;
        int unused = 0;
        feed(rec, false, times, unused);
        rec.stop();
        const auto [frames, fps] = countFrames(rec.videoPath());
        check(std::abs(fps - 30.0) < 0.01, "FPS файла = 30", std::to_string(fps));
        check(std::abs(frames / fps - 6.0) < 0.1, "17 FPS с камеры → видео длится 6 с",
              std::to_string(frames / fps) + " с");
    }
    {
        std::ifstream mf(rcfg.record_dir + "/manifest.csv");
        int lines = 0;
        std::string l;
        while (std::getline(mf, l)) ++lines;
        check(lines == 3, "manifest.csv: заголовок + 2 записи", std::to_string(lines) + " строк");
    }

    std::cout << "\nПротокол записи:\n";
    {
        RecordingProtocol p;
        PipelineConfig c3 = cfg;
        p.build({"like", "SWIPE_LEFT"}, c3);
        // like: 2 повтора × (2000 + 3000 + 1500), SWIPE_LEFT: 5 × (1500 + 1500 + 1500)
        check(std::abs(p.totalSec() - (2 * 6.5 + 5 * 4.5)) < 0.01, "Длительность протокола считается",
              std::to_string(p.totalSec()));
        p.start(0);
        std::vector<std::string> labels;
        for (int64_t t = 0; t <= 6500; t += 100) {
            p.update(t);
            if (labels.empty() || labels.back() != p.current().label) labels.push_back(p.current().label);
        }
        check(labels.size() >= 4 && labels[0] == "ignore" && labels[1] == "like" && labels[2] == "rest" &&
                  labels[3] == "ignore",
              "Шаги: ignore → like → rest → ignore");
        check(p.screenText(6500).rfind("GET READY: like (2/2)", 0) == 0, "Подсказка на экране — ASCII",
              p.screenText(6500));
    }

    std::cout << (g_failed == 0 ? "\nВсе тесты прошли.\n" : "\nЕсть упавшие тесты: " + std::to_string(g_failed) + "\n");
    return g_failed == 0 ? 0 : 1;
}
