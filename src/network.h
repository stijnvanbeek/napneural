#pragma once

#include <neuron.h>
#include <neuralfunctions.h>
#include <nap/core.h>
#include <audio/utility/vectorextension.h>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>

namespace neural
{

    class NAPAPI Network
    {
    public:
        using Layer = std::vector<std::unique_ptr<Neuron>>;

        struct Result
        {
			Result(const std::vector<Value>& inputs, const std::vector<Value>& outputs) : mInputs(inputs), mOutputs(outputs) { }
            std::vector<Value> mInputs;
            std::vector<Value> mOutputs;
        };

    public:
        Network();
        virtual ~Network();

        void addLayer(std::size_t size);
		void randomize();
		void optimize();

		void setActivationFunction(EActivationFunction mode);
		EActivationFunction getActivationFunction() const { return mActivationFunction; }

        void train(const std::vector<Result>& data, int epochs, int miniBatchSize, Value learningRate, bool log = false);
        void trainAsync(const std::vector<Result>& data, int miniBatchSize, Value learningRate, bool log = false);
        void train(const std::vector<const Result*>& data, Value learningRate);
        std::vector<Value> process(const std::vector<Value>& inputValues);
        void process(const std::vector<Value>& inputValues, std::vector<Value>& outputValues);
		std::vector<Value> getErrorMargins(const std::vector<Result>& data);

    private:
        void processInputValues(const std::vector<Value>& inputValues, bool optimized);
        std::vector<Value> getOutputValues() const;
        void getOutputValues(std::vector<Value>& outputValues) const;
        void trainEpoch(std::vector<const Result*>& shuffledData, int miniBatchSize, Value learningRate, bool log = false, int epochNr = 0);
        Value activate(Value value) const;
        nap::float8 activateVec(nap::float8 value) const;

        std::vector<Layer> mLayers;
        Sigmoid mSigmoid;
        Tanh mTanh;
        EActivationFunction mActivationFunction = EActivationFunction::Sigmoid;

        // Optimized processing: contiguous values per layer, transposed weight blocks and bias blocks per layer
        std::vector<std::vector<Value>> mOptimizedValues;
        std::vector<std::vector<nap::float8>> mOptimizedWeights;
        std::vector<std::vector<nap::float8>> mOptimizedBiases;
        bool mOptimized = false;

        std::mutex mMutex;
        std::thread mTrainThread;
        std::vector<Result> mAsyncTrainData;
        std::atomic<std::vector<Result>*> mAsyncTrainDataReady = { nullptr };
        std::atomic<int> mAsyncMiniBatchSize = 0;
        std::atomic<float> mAsyncLearningRate = 1.f;
        bool mAsyncLog = false;
        std::atomic<bool> mStopping = false;
        std::mutex mTrainConditionMutex;
        std::condition_variable mTrainCondition;
    };

}


