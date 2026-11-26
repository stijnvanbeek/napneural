#include "network.h"

#include <neuralfunctions.h>
#include <cassert>
#include <string>
#include <iostream>
#include <cmath>

namespace neural
{

    Network::Network() : mSigmoid(-10.f, 10.f, 256), mTanh(-10.f, 10.f, 256)
    {
        mTrainThread = std::thread([&](){
            std::vector<const Result*> shuffledData;
            int epoch = 1;
            int miniBatchSize = 0;
            float learningRate = 1.f;
            bool log = false;
            while (!mStopping)
            {
                // Sleep until new training data arrives, no busy polling when idle
                if (shuffledData.empty())
                {
                    std::unique_lock<std::mutex> lock(mTrainConditionMutex);
                    mTrainCondition.wait(lock, [&](){ return mStopping.load() || mAsyncTrainDataReady.load() != nullptr; });
                    if (mStopping)
                        break;
                }
                if (mAsyncTrainDataReady.load() != nullptr)
                {
                    shuffledData.clear();
                    for (auto& result : mAsyncTrainData)
                        shuffledData.emplace_back(&result);
                    mAsyncTrainDataReady.store(nullptr);
                    miniBatchSize = mAsyncMiniBatchSize.load();
                    learningRate = mAsyncLearningRate.load();
                    log = mAsyncLog;
                }
                if (!shuffledData.empty())
                    trainEpoch(shuffledData, miniBatchSize, learningRate, log, epoch++);
            }
        });
    }


    Network::~Network()
    {
        mStopping = true;
        mTrainCondition.notify_all();
        mTrainThread.join();
    }


    void Network::addLayer(std::size_t size)
    {
        std::lock_guard<std::mutex> lock(mMutex);

        Layer* previousLayer = nullptr;

        mLayers.emplace_back();
		if (mLayers.size() > 1)
			previousLayer = &mLayers[mLayers.size() - 2];
        auto& newLayer = mLayers.back();

        for (auto i = 0; i < size; ++i)
        {
            auto newNeuron = std::make_unique<Neuron>(i, mSigmoid);
            if (previousLayer)
            {
                for (auto& previousNeuron : *previousLayer)
                    previousNeuron->addOutput(*newNeuron);
            }
            newLayer.emplace_back(std::move(newNeuron));
        }
    }


	void Network::randomize()
	{
        std::lock_guard<std::mutex> lock(mMutex);

		for (auto& layer : mLayers)
			for (auto& neuron : layer)
			{
				for (auto i = 0; i < neuron->getInputCount(); ++i)
					neuron->getInput(i).setWeight(neural::random(0.f, 1.f));
			}
		mOptimized = false;
	}


    void Network::setActivationFunction(EActivationFunction mode)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mActivationFunction = mode;
    }


    Value Network::activate(Value value) const
    {
        // Single-lane version of the vectorized table lookup below
        nap::float8 lanes = activateVec(nap::float8(value));
        return lanes[0];
    }


    nap::float8 Network::activateVec(nap::float8 value) const
    {
        // Select the lookup table once, map all 8 lanes into table space using vector
        // instructions, only the two table reads and the interpolation per lane stay scalar
        const Value* table = mSigmoid.data();
        int entryCount = mSigmoid.entryCount();
        Value tableMin = mSigmoid.getMin();
        Value inverseRange = mSigmoid.getInverseRange();
        if (mActivationFunction == EActivationFunction::Tanh)
        {
            table = mTanh.data();
            entryCount = mTanh.entryCount();
            tableMin = mTanh.getMin();
            inverseRange = mTanh.getInverseRange();
        }
        float maxIndex = float(entryCount - 1);

        // proportion in [0, 1] maps the value into the table's range, scaled to table indices;
        // values outside the range saturate, both activation functions are flat out there
        nap::float8 scaled = (value - nap::float8(tableMin)) * nap::float8(inverseRange) * nap::float8(maxIndex);

        nap::float8 result;
        for (int lane = 0; lane < 8; ++lane)
        {
            float index = scaled[lane];
            if (index < 0.f)
                index = 0.f;
            else if (index > maxIndex)
                index = maxIndex;
            int left = int(index);
            float lerp = index - float(left);
            if (left >= entryCount - 1)
            {
                left = entryCount - 2;
                lerp = 1.f;
            }
            result[lane] = table[left] * (1.f - lerp) + lerp * table[left + 1];
        }
        return result;
    }


    void Network::optimize()
    {
        std::lock_guard<std::mutex> lock(mMutex);

        // Flatten the network: contiguous values per layer, per layer a transposed weight matrix
        // and bias blocks, so every layer processes as a matrix-vector multiply over 8 output neurons at a time
        size_t layerCount = mLayers.size();
        mOptimizedValues.assign(layerCount, {});
        mOptimizedWeights.assign(layerCount, {});
        mOptimizedBiases.assign(layerCount, {});

        for (size_t layerIndex = 0; layerIndex < layerCount; ++layerIndex)
        {
            auto& layer = mLayers[layerIndex];
            size_t outputCount = layer.size();
            size_t groupCount = (outputCount + 7) / 8;
            mOptimizedValues[layerIndex].resize(groupCount * 8, 0.f);

            // The input layer holds values only
            if (layerIndex == 0)
                continue;

            size_t inputCount = mLayers[layerIndex - 1].size();
            auto& weights = mOptimizedWeights[layerIndex];
            auto& biases = mOptimizedBiases[layerIndex];
            weights.assign(inputCount * groupCount, nap::float8(0.f));
            biases.assign(groupCount, nap::float8(0.f));

            // Transposed layout: block [inputIndex][group] holds the weights of the 8 output
            // neurons in group for one input, lane = output neuron within the group
            for (size_t outputIndex = 0; outputIndex < outputCount; ++outputIndex)
            {
                auto& neuron = layer[outputIndex];
                size_t group = outputIndex / 8;
                size_t lane = outputIndex % 8;
                biases[group][lane] = neuron->getBias();
                for (size_t inputIndex = 0; inputIndex < inputCount; ++inputIndex)
                    weights[inputIndex * groupCount + group][lane] = neuron->getInput(inputIndex).getWeight();
            }
        }
        mOptimized = true;
    }


    void Network::trainEpoch(std::vector<const Result*>& shuffledData, int miniBatchSize, Value learningRate, bool log, int epochNr)
    {
        // Shuffle the test data
        for (auto i = 0; i < shuffledData.size(); ++i)
        {
            int j = neural::random(0, shuffledData.size() - 1);
            std::swap(shuffledData[i], shuffledData[j]);
        }

        // Split shuffled training data up into mini batches
        std::vector<std::vector<const Result*>> miniBatches;
        miniBatches.emplace_back();
        for (auto i = 0; i < shuffledData.size(); ++i)
        {
            if (miniBatches.back().size() < miniBatchSize)
                miniBatches.back().emplace_back(shuffledData[i]);
            else
                miniBatches.emplace_back();
        }

        // Loop through mini batches
        for (auto& batch : miniBatches)
        {
            train(batch, learningRate);
        }

        // Log the current input and output data
        if (log)
        {
            std::string output;
            output.append("epoch " + std::to_string(epochNr));
            output.append(" input (");
            for (auto& neuron : *mLayers.begin())
            {
                output.append(std::to_string(neuron->getValue()));
                if (neuron != mLayers.begin()->back())
                    output.append(", ");
            }
            output.append(") output (");
            for (auto& neuron : mLayers.back())
            {
                output.append(std::to_string(neuron->getValue()));
                if (neuron != mLayers.back().back())
                    output.append(", ");
            }
            output.append(")");
            std::cout << output << std::endl;
        }
    }


    void Network::train(const std::vector<Result>& data, int epochs, int miniBatchSize, Value learningRate, bool log)
    {
        std::vector<const Result*> shuffledData;
        for (auto& result : data)
            shuffledData.emplace_back(&result);

        // Loop through epochs
        for (auto epoch = 0; epoch < epochs; ++epoch)
            trainEpoch(shuffledData, miniBatchSize, learningRate, log, epoch);
    }


    void Network::trainAsync(const std::vector<Result>& data, int miniBatchSize, Value learningRate, bool log)
    {
        mAsyncTrainData = data;
        mAsyncMiniBatchSize = miniBatchSize;
        mAsyncLearningRate = learningRate;
        mAsyncLog = log;
        mAsyncTrainDataReady.store(&mAsyncTrainData);
        mTrainCondition.notify_one();
    }


	void Network::train(const std::vector<const Result*>& data, Value learningRate)
	{
        std::lock_guard<std::mutex> lock(mMutex);

		// Create and zero the weight and bias delta data
		std::vector<std::vector<std::vector<Value>>> mWeightDeltas(mLayers.size());
		std::vector<std::vector<Value>> mBiasDeltas(mLayers.size());
		for (auto i = 0; i < mLayers.size(); ++i)
		{
			auto& layerWeightDeltas = mWeightDeltas[i];
			layerWeightDeltas.resize(mLayers[i].size());
			auto& layerBiasDeltas = mBiasDeltas[i];
			layerBiasDeltas.resize(mLayers[i].size(), 0.f);
			for (auto neuronIndex = 0; neuronIndex < mLayers[i].size(); ++neuronIndex)
				layerWeightDeltas[neuronIndex].resize(mLayers[i][neuronIndex]->getInputCount(), 0.f);
		}

		// Perform back propagation for all data pairs
		for (auto& result : data)
		{
			// Back propagation reads the neuron values, always use the scalar forward pass here
			processInputValues(result->mInputs, false);

			// Loop backwards through all layers, include the output layer, exclude the input layer
			for (auto layerIndex = mLayers.size() - 1; layerIndex > 0; --layerIndex)
			{
				auto& layer = mLayers[layerIndex];
				for (auto neuronIndex = 0; neuronIndex < layer.size(); ++neuronIndex)
				{
					auto& neuron = layer[neuronIndex];
					auto& neuronWeightDeltas = mWeightDeltas[layerIndex][neuronIndex];
					auto neuronBackProp = std::move(neuron->getBackPropagationDeltas(result->mOutputs));
					for (auto i = 0; i < neuronBackProp.mWeights.size(); ++i)
						neuronWeightDeltas[i] += neuronBackProp.mWeights[i];
					mBiasDeltas[layerIndex][neuronIndex] += neuronBackProp.mBias;
				}
			}
		}

		// Divide the weight and bias deltas by the batch size to get averages
		for (auto& layerDeltas : mWeightDeltas)
			for (auto& neuronDeltas : layerDeltas)
				for (auto& weightDelta : neuronDeltas)
					weightDelta /= data.size();

		for (auto& layerDeltas : mBiasDeltas)
			for (auto& biasDelta : layerDeltas)
				biasDelta /= data.size();

		// Shift the weights and biases using the delta data
		for (auto layerIndex = 0; layerIndex < mLayers.size(); layerIndex++)
		{
			auto& layer = mLayers[layerIndex];
			for (auto neuronIndex = 0; neuronIndex < layer.size(); neuronIndex++)
			{
				auto& neuron = layer[neuronIndex];
				for (auto inputIndex = 0; inputIndex < neuron->getInputCount(); ++inputIndex)
				{
					auto& input = neuron->getInput(inputIndex);
					input.setWeight(input.getWeight() + mWeightDeltas[layerIndex][neuronIndex][inputIndex] * learningRate);
				}
				neuron->setBias(mBiasDeltas[layerIndex][neuronIndex]);
			}
		}
		mOptimized = false;
	}


    std::vector<Value> Network::process(const std::vector<Value>& inputValues)
    {
    	if (mOptimized)
    	{
    		// We are working with optimized copies, no lock needed
    		processInputValues(inputValues, true);
    		std::vector<Value> result = getOutputValues();
    		return result;
    	}
    	else
    	{
    		std::lock_guard<std::mutex> lock(mMutex);
    		processInputValues(inputValues, false);
    		std::vector<Value> result = getOutputValues();
    		return result;
    	}
    }


	void Network::process(const std::vector<Value> &inputValues, std::vector<Value> &outputValues)
	{
    	if (mOptimized)
    	{
    		// We are working with optimized copies, no lock needed
    		processInputValues(inputValues, true);
    		getOutputValues(outputValues);
    	}
    	else
    	{
    		std::lock_guard<std::mutex> lock(mMutex);
    		processInputValues(inputValues, false);
    		getOutputValues(outputValues);
    	}
    }


	std::vector<Value> Network::getErrorMargins(const std::vector<Result>& data)
    {
        std::lock_guard<std::mutex> lock(mMutex);

        std::vector<Value> result(data.begin()->mOutputs.size(), 0.f);

        for (auto i = 0; i < data.size(); ++i)
        {
            processInputValues(data[i].mInputs, mOptimized);
            auto outputValues = getOutputValues();
            for (auto outputIndex = 0; outputIndex < result.size(); ++outputIndex)
                result[outputIndex] += fabs(data[i].mOutputs[outputIndex] - outputValues[outputIndex]);
        }

        for (auto& value : result)
            value /= data.size();

        return result;
    }


    void Network::processInputValues(const std::vector<Value>& inputValues, bool optimized)
    {
        assert(mLayers.size() > 1);
        assert(inputValues.size() == mLayers.begin()->size());

        if (optimized)
        {
            // Copy the input values and run every layer as a transposed matrix-vector multiply
            auto& inputBuffer = mOptimizedValues[0];
            for (size_t i = 0; i < inputValues.size(); ++i)
                inputBuffer[i] = inputValues[i];

            for (size_t layerIndex = 1; layerIndex < mLayers.size(); ++layerIndex)
            {
                const auto& layerInputValues = mOptimizedValues[layerIndex - 1];
                auto& layerOutputValues = mOptimizedValues[layerIndex];
                const auto& weights = mOptimizedWeights[layerIndex];
                const auto& biases = mOptimizedBiases[layerIndex];
                size_t inputCount = mLayers[layerIndex - 1].size();
                size_t outputCount = mLayers[layerIndex].size();
                size_t groupCount = (outputCount + 7) / 8;

                // Every float8 accumulator holds the running sums of 8 output neurons,
                // each input broadcasts its value across the lanes of one weight block
                for (size_t group = 0; group < groupCount; ++group)
                {
                    nap::float8 accumulator = biases[group];
                    for (size_t inputIndex = 0; inputIndex < inputCount; ++inputIndex)
                        accumulator = accumulator + weights[inputIndex * groupCount + group] * nap::float8(layerInputValues[inputIndex]);
                    nap::float8 activated = activateVec(accumulator);
                    for (size_t lane = 0; lane < 8; ++lane)
                    {
                        size_t outputIndex = group * 8 + lane;
                        if (outputIndex < outputCount)
                            layerOutputValues[outputIndex] = activated[lane];
                    }
                }
            }
            return;
        }

        auto& inputLayer = *mLayers.begin();
        for (auto i = 0; i < inputValues.size(); ++i)
            inputLayer[i]->setValue(inputValues[i]);

        for (auto layerIndex = 1; layerIndex < mLayers.size(); ++layerIndex) {
            for (auto &neuron : mLayers[layerIndex])
                neuron->calculateValue(mActivationFunction);
        }
    }


    std::vector<Value> Network::getOutputValues() const
    {
        std::vector<Value> outputValues;
    	getOutputValues(outputValues);
        return std::move(outputValues);
    }


	void Network::getOutputValues(std::vector<Value> &outputValues) const
	{
    	auto& outputLayer = mLayers.back();
    	outputValues.resize(outputLayer.size());
    	if (mOptimized)
    	{
    		// Read the values from the optimized buffer
    		const auto& buffer = mOptimizedValues.back();
    		for (auto i = 0; i < outputLayer.size(); ++i)
    			outputValues[i] = buffer[i];
    		return;
    	}
    	for (auto i = 0; i < outputLayer.size(); ++i)
    		outputValues[i] = outputLayer[i]->getValue();
	}

}
