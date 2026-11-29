#pragma once


#include "VisionInference.h"

#include <memory> // for std::unique_ptr

namespace vi
{
	struct ResultDeleter
	{
		void operator()(VI_ResultHandle result) const noexcept
		{
			VI_ResultRelease(result);
		}
	};

	using Result = std::unique_ptr<VI_ResultContext, ResultDeleter>;

	[[nodiscard]] inline Result RetainResult(VI_ResultHandle result) noexcept
	{
		VI_ResultRetain(result);

		return Result{ result };
	}

    struct RequestDeleter
    {
        void operator()(VI_RequestHandle request) const noexcept
        {
            VI_RequestRelease(request);
        }
    };
    using Request = std::unique_ptr<VI_RequestContext, RequestDeleter>;
}