#include "ns3/seq-ts-header.h"
#include <algorithm>

#include "ns3/core-module.h"
#include "ns3/energy-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/wifi-module.h"

#include <fstream>
#include <iomanip>
#include <map>
#include <string>
#include <vector>

using namespace ns3;

struct Frame
{
    std::string kind;
    uint32_t round;
    uint32_t bytes;
    double sent;
    double received = -1;
};

class Traffic
{
  public:
    std::vector<Frame> frames;
    std::map<uint32_t, uint32_t> deliveredDown;
    std::vector<Ptr<Socket>> listeners;

    void Listen(Ptr<Node> node, uint16_t port)
    {
        auto socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
        NS_ABORT_MSG_IF(socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), port)) < 0,
                        "Cannot bind receiver");
        socket->SetRecvCallback(MakeCallback(&Traffic::Receive, this));
        listeners.push_back(socket);
    }

    void Send(Ptr<Socket> socket, std::string kind, uint32_t round, uint32_t bytes,
              uint32_t requiredDown)
    {
        if (kind == "up" && deliveredDown[round] != requiredDown)
        {
            return;
        }
        uint32_t id = frames.size();
        frames.push_back({kind, round, bytes, Simulator::Now().GetSeconds()});
        SeqTsHeader header;
        header.SetSeq(id);
        auto packet = Create<Packet>(bytes - header.GetSerializedSize());
        packet->AddHeader(header);
        socket->Send(packet);
    }

    void Receive(Ptr<Socket> socket)
    {
        while (auto packet = socket->Recv())
        {
            SeqTsHeader header;
            if (packet->RemoveHeader(header) == 0 || header.GetSeq() >= frames.size())
            {
                continue;
            }
            auto& frame = frames[header.GetSeq()];
            if (frame.received < 0)
            {
                frame.received = Simulator::Now().GetSeconds();
                if (frame.kind == "down")
                {
                    ++deliveredDown[frame.round];
                }
            }
        }
    }
};

Ptr<Socket>
Sender(Ptr<Node> node, Ipv4Address address, uint16_t port)
{
    auto socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
    NS_ABORT_MSG_IF(socket->Connect(InetSocketAddress(address, port)) < 0, "Cannot connect");
    return socket;
}

int
main(int argc, char** argv)
{
    uint32_t windows = 19200;
    uint32_t rounds = 12;
    uint32_t modelBytes = 1024;
    uint32_t seed = 1;
    double depth = 1400;
    std::string scenario = "nominal";
    std::string output = "trace.csv";
    CommandLine cmd;
    cmd.AddValue("windows", "Sensor frames", windows);
    cmd.AddValue("rounds", "Federated rounds", rounds);
    cmd.AddValue("modelBytes", "Float32 model bytes in each direction", modelBytes);
    cmd.AddValue("seed", "Random run number", seed);
    cmd.AddValue("depth", "Mine depth in meters", depth);
    cmd.AddValue("scenario", "nominal or stressed", scenario);
    cmd.AddValue("output", "Trace output path", output);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_IF((scenario != "nominal" && scenario != "stressed") ||
                        windows == 0 || rounds == 0 || modelBytes < 12,
                    "Invalid simulation configuration");
    RngSeedManager::SetSeed(4781);
    RngSeedManager::SetRun(seed);
    bool stressed = scenario == "stressed";

    // Four sensor/relay nodes, a gateway, a local server, and a federated endpoint.
    NodeContainer nodes;
    nodes.Create(7);
    NodeContainer tunnel;
    for (uint32_t i = 0; i < 5; ++i)
    {
        tunnel.Add(nodes.Get(i));
    }
    MobilityHelper mobility;
    auto positions = CreateObject<ListPositionAllocator>();
    double spacing = 19 + depth / 220 + (stressed ? 14 : 0);
    for (uint32_t i = 0; i < 5; ++i)
    {
        positions->Add(Vector(i * spacing, 0, -depth));
    }
    mobility.SetPositionAllocator(positions);
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobility.Install(tunnel);

    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel", "Exponent",
                               DoubleValue(stressed ? 3.15 : 2.7));
    channel.AddPropagationLoss("ns3::NakagamiPropagationLossModel");
    auto wifiChannel = channel.Create();
    YansWifiPhyHelper phy;
    phy.SetChannel(wifiChannel);
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211g);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue("ErpOfdmRate24Mbps"),
                                 "ControlMode", StringValue("ErpOfdmRate6Mbps"));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    auto radios = wifi.Install(phy, mac, tunnel);

    BasicEnergySourceHelper battery;
    battery.Set("BasicEnergySourceInitialEnergyJ", DoubleValue(10000.0));
    auto sources = battery.Install(tunnel);
    WifiRadioEnergyModelHelper radioEnergy;
    radioEnergy.Install(radios, sources);

    InternetStackHelper internet;
    Ipv4StaticRoutingHelper routing;
    internet.SetRoutingHelper(routing);
    internet.Install(nodes);
    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.255.0");
    auto wifiIp = address.Assign(radios);

    PointToPointHelper wired;
    wired.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
    wired.SetChannelAttribute("Delay", StringValue("1ms"));
    auto gatewayLink = wired.Install(nodes.Get(0), nodes.Get(5));
    address.SetBase("10.2.0.0", "255.255.255.0");
    auto gatewayIp = address.Assign(gatewayLink);

    wired.SetDeviceAttribute("DataRate", StringValue(stressed ? "256kbps" : "2Mbps"));
    wired.SetChannelAttribute("Delay", StringValue(stressed ? "60ms" : "12ms"));
    auto backhaul = wired.Install(nodes.Get(5), nodes.Get(6));
    address.SetBase("10.3.0.0", "255.255.255.0");
    auto backhaulIp = address.Assign(backhaul);
    for (uint32_t i = 0; i < 2; ++i)
    {
        auto loss = CreateObject<RateErrorModel>();
        loss->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
        loss->SetRate((stressed ? 0.065 : 0.005) + depth / 100000.0);
        loss->AssignStreams(50 + i);
        backhaul.Get(i)->SetAttribute("ReceiveErrorModel", PointerValue(loss));
    }
    wifi.AssignStreams(radios, 100);

    for (uint32_t i = 1; i < 5; ++i)
    {
        routing.GetStaticRouting(nodes.Get(i)->GetObject<Ipv4>())->AddHostRouteTo(
            gatewayIp.GetAddress(1), wifiIp.GetAddress(i - 1), 1);
    }

    Traffic traffic;
    traffic.Listen(nodes.Get(5), 9000);
    traffic.Listen(nodes.Get(5), 9001);
    traffic.Listen(nodes.Get(6), 9002);
    std::vector<Ptr<Socket>> sensors;
    for (uint32_t i = 1; i < 5; ++i)
    {
        sensors.push_back(Sender(nodes.Get(i), gatewayIp.GetAddress(1), 9000));
    }
    auto down = Sender(nodes.Get(6), backhaulIp.GetAddress(0), 9001);
    auto up = Sender(nodes.Get(5), backhaulIp.GetAddress(1), 9002);

    double interval = stressed ? 0.012 : 0.030;
    for (uint32_t i = 0; i < windows; ++i)
    {
        Simulator::Schedule(Seconds(1 + i * interval), &Traffic::Send, &traffic,
                            sensors[i % sensors.size()], "sensor", i, 256, 0);
    }
    constexpr uint32_t chunk = 1000;
    uint32_t fragments = (modelBytes + chunk - 1) / chunk;
    double roundSpan = 2.0 + fragments * 0.10;
    double start = 3 + windows * interval;
    for (uint32_t r = 0; r < rounds; ++r)
    {
        for (uint32_t f = 0; f < fragments; ++f)
        {
            uint32_t bytes = std::min(chunk, modelBytes - f * chunk) + 12;
            double time = start + r * roundSpan + f * 0.045;
            Simulator::Schedule(Seconds(time), &Traffic::Send, &traffic, down, "down", r,
                                bytes, 0);
            Simulator::Schedule(Seconds(time + roundSpan / 2), &Traffic::Send, &traffic, up,
                                "up", r, bytes, fragments);
        }
    }
    double end = start + rounds * roundSpan;
    Simulator::Stop(Seconds(end));
    Simulator::Run();

    double joules = 0;
    for (auto it = sources.Begin(); it != sources.End(); ++it)
    {
        joules += (*it)->GetInitialEnergy() - (*it)->GetRemainingEnergy();
    }
    std::ofstream file(output);
    NS_ABORT_MSG_IF(!file, "Cannot open trace output");
    file << std::setprecision(12);
    file << "kind,index,bytes,sent_s,received_s\n";
    for (const auto& frame : traffic.frames)
    {
        file << frame.kind << ',' << frame.round << ',' << frame.bytes << ',' << frame.sent
             << ',' << frame.received << '\n';
    }
    file << "summary,0," << fragments << ',' << end << ',' << joules << '\n';
    Simulator::Destroy();
}
