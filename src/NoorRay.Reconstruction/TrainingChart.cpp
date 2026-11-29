#include "NoorRay.Reconstruction/TrainingChart.h"

#include <format>

#include "RmlKit/UI/Backend/Fatal.h"

namespace NoorRay::Reconstruction {

void TrainingHistory::record(const TrainerStatus& status) {
    if (status.iteration <= 0)
        return;
    const auto iteration = static_cast<float>(status.iteration);
    if (!loss.empty() && iteration < loss.back().x)
        clear();
    if (!loss.empty() && iteration == loss.back().x)
        return;
    if (status.loss > 0.0)
        loss.push_back({iteration, static_cast<float>(status.loss)});
    if (status.psnr > 0.0 && (psnr.empty() || static_cast<float>(status.psnr) != psnr.back().y))
        psnr.push_back({iteration, static_cast<float>(status.psnr)});
}

void TrainingHistory::clear() {
    loss.clear();
    psnr.clear();
}

void TrainingHistory::show(Rml::ElementDocument& document) {
    send(lossFeed, document, "recon-loss", loss);
    send(psnrFeed, document, "recon-psnr", psnr);
}

void TrainingHistory::forget() {
    lossFeed = {};
    psnrFeed = {};
}

void TrainingHistory::send(Feed& feed, Rml::ElementDocument& document, const std::string_view id, const std::vector<RmlKit::UI::LinePoint>& points) {
    Rml::Element* found = document.GetElementById(Rml::String(id));
    if (!found || found->GetTagName() != "line-chart")
        RmlKit::UI::fatal(std::format("The Differentiable Rendering window has no line-chart with the id {}", id));
    auto* chart = static_cast<RmlKit::UI::LineChartElement*>(found);
    if (chart != feed.chart || feed.sent > points.size()) {
        chart->setSeries(0, id == "recon-loss" ? "Loss" : "Test PSNR", points);
        feed = {chart, points.size()};
        return;
    }
    for (; feed.sent < points.size(); ++feed.sent)
        chart->append(0, points[feed.sent]);
}

}
