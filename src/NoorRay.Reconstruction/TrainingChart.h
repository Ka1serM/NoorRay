#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include <RmlUi/Core/ElementDocument.h>

#include "NoorRay.Reconstruction/Trainer.h"
#include "RmlKit/UI/Controls/LineChartElement.h"

namespace NoorRay::Reconstruction {

//! The loss of every trained iteration and the PSNR of every test evaluation since the training started, which two RmlKit line charts show.
class TrainingHistory {
public:
    //! Adds the values of a new iteration; an iteration below the last one starts a new history, as after a restart.
    void record(const TrainerStatus& status);
    void clear();
    //! Sends the charts of the document the points they do not have yet; a new chart or a cleared history gets all of them.
    void show(Rml::ElementDocument& document);
    //! The charts of a closed window are gone, so the next document gets the whole history.
    void forget();

    bool isEmpty() const { return loss.empty(); }
    bool hasPsnr() const { return !psnr.empty(); }

private:
    struct Feed {
        RmlKit::UI::LineChartElement* chart = nullptr;
        std::size_t sent = 0;
    };

    static void send(Feed& feed, Rml::ElementDocument& document, std::string_view id, const std::vector<RmlKit::UI::LinePoint>& points);

    std::vector<RmlKit::UI::LinePoint> loss;
    std::vector<RmlKit::UI::LinePoint> psnr;
    Feed lossFeed;
    Feed psnrFeed;
};

}
