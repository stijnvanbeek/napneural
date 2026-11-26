#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <iostream>
#include <thread>
#include <sys/mman.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <mach/task_policy.h>
#endif

#include <network.h>

std::atomic<bool> running = { true };
std::atomic<bool> loggin = { false };

using Clock = std::chrono::steady_clock;

const auto neuronPerLayer = 256;

neural::Network network;
std::vector<neural::Value> inputs(neuronPerLayer);
std::vector<neural::Value> outputs(neuronPerLayer);

int missedDeadlines = 0;
int lateWakeups = 0;
Clock::duration timeSpent;
Clock::duration wcet = Clock::duration::zero();
long inferenceCount = 0;

void setRealtimePriority(int priority = 80)
{
#ifdef __APPLE__
	mach_timebase_info_data_t timebase;
	mach_timebase_info(&timebase);

	thread_time_constraint_policy_data_t policy{};
	policy.period = 100'000ull * timebase.denom / timebase.numer;
	policy.computation = 50'000ull * timebase.denom / timebase.numer;
	policy.constraint = 100'000ull * timebase.denom / timebase.numer;
	policy.preemptible = 0;

	// Apply to the calling thread
	mach_port_t machThread = pthread_mach_thread_np(pthread_self());
	kern_return_t ret = thread_policy_set(machThread, THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&policy,
		THREAD_TIME_CONSTRAINT_POLICY_COUNT);
	if (ret != KERN_SUCCESS)
		std::cerr << "RT priority failed: kern_return_t " << ret << std::endl;

	thread_latency_qos_policy_data_t latencyPolicy{};
	latencyPolicy.thread_latency_qos_tier = LATENCY_QOS_TIER_0;
	thread_policy_set(machThread, THREAD_LATENCY_QOS_POLICY,
		(thread_policy_t)&latencyPolicy, THREAD_LATENCY_QOS_POLICY_COUNT);

#else
	sched_param param{};
	param.sched_priority = priority;
	int ret = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
	if (ret != 0)
		std::cerr << "RT priority failed: " << strerror(ret) << std::endl;
#endif
}


void rtLoop()
{
	mlockall(MCL_CURRENT | MCL_FUTURE);

	setRealtimePriority();

	const auto slice = std::chrono::microseconds(100);
	const auto budget = std::chrono::microseconds(50);
	const auto allowedWakeupJitter = std::chrono::microseconds(50);
	Clock::time_point next = Clock::now();
	Clock::time_point now = Clock::now();

	while (running)
	{
		now = Clock::now();
		if (now - next > allowedWakeupJitter)
			if (loggin)
				lateWakeups++;
		network.process(inputs, outputs);

		if (loggin)
		{
			inferenceCount++;
			auto execution_time = Clock::now() - now;
			if (execution_time > wcet)
				wcet = execution_time;
			timeSpent += execution_time;
			if (Clock::now() > now + budget)
				missedDeadlines++;
		}
		next += slice;
		std::this_thread::sleep_until(next);
	}
}

int main()
{
	for (int i = 0; i < 3; ++i)
		network.addLayer(neuronPerLayer);
	network.randomize();
	network.optimize();
	network.setActivationFunction(neural::EActivationFunction::Tanh);

	std::thread t(rtLoop);

	std::cout  << "Warming up..." << std::endl;
	for (int i = 0; i < 4; ++i)
	{
		std::cout << i << std::endl;
		std::this_thread::sleep_for(std::chrono::seconds(1));
	}

	std::cout  << "Starting measurement..." << std::endl;
	loggin = true;
	for (int i = 0; i < 60; ++i)
	{
		std::cout << i << std::endl;
		std::this_thread::sleep_for(std::chrono::seconds(1));
	}
	running = false;

	t.join();

	std::cout << "Missed deadines: " << missedDeadlines << std::endl;
	std::cout << "Late wakeups: " << lateWakeups << std::endl;
	auto averageTime = timeSpent / inferenceCount;
	std::cout << "Number of inferences: " << inferenceCount << std::endl;
	std::cout << "Average inference duration: " << std::chrono::duration<double, std::micro>(averageTime).count() << " microsec" << std::endl;
	std::cout << "Worst case inference duration: " << std::chrono::duration<double, std::micro>(wcet).count() << " microsec" << std::endl;
}
