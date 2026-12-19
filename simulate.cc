// One event per departure epoch. The independent Bernoulli offered packets
// share a modulated arrival probability. A departure epoch never idles.
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include <iostream>
#include <cmath>
#include <string>
using namespace ns3;
class Trial {
public:
    Ptr<DropTailQueue<Packet>> queue = CreateObject<DropTailQueue<Packet>>();
    Ptr<UniformRandomVariable> rv = CreateObject<UniformRandomVariable>();
    unsigned step=0, tag=0;
    double p0=.2;
    bool high=false;
    void fire() {
        if(!queue->IsEmpty()) queue->Dequeue();
        if(step>=1024) std::cout << tag << ',' << (step-1024) << ',' << queue->GetNPackets() << '\n';
        if(++step==1024+65537) return;
        if(rv->GetValue() < (high ? 0.08 : 0.035)) high=!high;
        const double p=high?0.90:p0;
        for(int i=0;i<2;i++) if(rv->GetValue()<p) queue->Enqueue(Create<Packet>(9000));
        // If the queue is empty, the next arrival is the next departure.
        if(queue->IsEmpty()) queue->Enqueue(Create<Packet>(9000));
        Simulator::Schedule(NanoSeconds(7200), &Trial::fire, this);
    }
};
int main() {
    RngSeedManager::SetSeed(45271);
    RngSeedManager::SetRun(1);
    std::cout << "trial,event,depth\n";
    for(unsigned i=0;i<24;i++) {
        Trial t; t.tag=i; t.rv->SetStream(101+i);
        t.p0=0.12+0.1*(i%3);
        t.queue->SetMaxSize(QueueSize(i<12?"32p":"128p"));
        Simulator::ScheduleNow(&Trial::fire,&t);
        Simulator::Run(); Simulator::Destroy();
    }
}
