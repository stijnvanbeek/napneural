#pragma once

#include <neuraltypes.h>
#include <vector>

namespace neural
{

    Value sigmoid(Value x);
    Value sigmoidDerivative(Value x);
    Value random(Value low, Value high);

    class Sigmoid
    {
    public:
        Sigmoid(Value min, Value max, int n);

        Value get(Value x);
        Value getDerivative(Value x);

        const Value* data() const { return mValues.data(); }
        int entryCount() const { return static_cast<int>(mValues.size()); }
        Value getMin() const { return mMin; }
        Value getMax() const { return mMax; }
        Value getInverseRange() const { return mInverseRange; }

    private:
        std::vector<Value> mValues;
        Value mMin = 0.f;
        Value mMax = 1.f;
        Value mInverseRange = 1.f;
    };


    class Tanh
    {
    public:
        Tanh(Value min, Value max, int n);

        Value get(Value x);

        const Value* data() const { return mValues.data(); }
        int entryCount() const { return static_cast<int>(mValues.size()); }
        Value getMin() const { return mMin; }
        Value getMax() const { return mMax; }
        Value getInverseRange() const { return mInverseRange; }

    private:
        std::vector<Value> mValues;
        Value mMin = -1.f;
        Value mMax = 1.f;
        Value mInverseRange = 1.f;
    };

}