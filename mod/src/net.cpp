// Bilerek Geode başlıklarını içermiyor: winsock2 / windows.h sırası sorun çıkarmasın.
#include "net.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
    using sock_t = SOCKET;
    static constexpr sock_t BAD_SOCK = INVALID_SOCKET;
    static int lastSockErr() { return WSAGetLastError(); }
    static void closeSock(sock_t s) { closesocket(s); }
    static bool wsaInit() {
        static bool ok = [] {
            WSADATA d;
            return WSAStartup(MAKEWORD(2, 2), &d) == 0;
        }();
        return ok;
    }
#else
    #include <arpa/inet.h>
    #include <cerrno>
    #include <fcntl.h>
    #include <netdb.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <poll.h>
    #include <sys/socket.h>
    #include <unistd.h>
    using sock_t = int;
    static constexpr sock_t BAD_SOCK = -1;
    static int lastSockErr() { return errno; }
    static void closeSock(sock_t s) { ::close(s); }
    static bool wsaInit() { return true; }
#endif

namespace rlnet {

static sock_t S(int64_t fd) { return static_cast<sock_t>(fd); }

// fd için okunabilir/yazılabilir olmayı bekle. >0 hazır, 0 zaman aşımı, <0 hata
static int waitFd(sock_t fd, bool forWrite, int timeoutMs) {
#ifdef _WIN32
    WSAPOLLFD p{};
    p.fd = fd;
    p.events = forWrite ? POLLWRNORM : POLLRDNORM;
    return WSAPoll(&p, 1, timeoutMs);
#else
    pollfd p{};
    p.fd = fd;
    p.events = forWrite ? POLLOUT : POLLIN;
    int r;
    do { r = ::poll(&p, 1, timeoutMs); } while (r < 0 && errno == EINTR);
    return r;
#endif
}

static void setNonBlocking(sock_t fd, bool nb) {
#ifdef _WIN32
    u_long mode = nb ? 1 : 0;
    ioctlsocket(fd, FIONBIO, &mode);
#else
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, nb ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
#endif
}

Client::~Client() { close(); }

void Client::close() {
    if (m_fd != -1) {
        closeSock(S(m_fd));
        m_fd = -1;
    }
    m_rx.clear();
    m_rxPos = 0;
}

bool Client::connect(std::string const& host, uint16_t port, int timeoutMs) {
    close();
    if (!wsaInit()) { m_err = "WSAStartup basarisiz"; return false; }

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    auto portStr = std::to_string(port);
    if (getaddrinfo(host.c_str(), portStr.c_str(), &hints, &res) != 0 || !res) {
        m_err = "Adres cozumlenemedi: " + host;
        return false;
    }

    sock_t fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd == BAD_SOCK) {
        freeaddrinfo(res);
        m_err = "socket() hatasi";
        return false;
    }

    setNonBlocking(fd, true);
    int r = ::connect(fd, res->ai_addr, static_cast<int>(res->ai_addrlen));
    freeaddrinfo(res);
    if (r != 0) {
        int e = lastSockErr();
#ifdef _WIN32
        bool inProgress = (e == WSAEWOULDBLOCK);
#else
        bool inProgress = (e == EINPROGRESS);
#endif
        if (!inProgress) {
            closeSock(fd);
            m_err = "Baglanilamadi (" + std::to_string(e) + ")";
            return false;
        }
        if (waitFd(fd, true, timeoutMs) <= 0) {
            closeSock(fd);
            m_err = "Baglanti zaman asimi";
            return false;
        }
        int soErr = 0;
        socklen_t len = sizeof(soErr);
        getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&soErr), &len);
        if (soErr != 0) {
            closeSock(fd);
            m_err = "Baglanilamadi (" + std::to_string(soErr) + ")";
            return false;
        }
    }
    setNonBlocking(fd, false);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<char const*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<char const*>(&one), sizeof(one));
#endif

    m_fd = static_cast<int64_t>(fd);
    m_err.clear();
    return true;
}

bool Client::sendAll(uint8_t const* data, size_t len) {
    if (m_fd == -1) return false;
    size_t sent = 0;
    while (sent < len) {
#if defined(_WIN32)
        int n = ::send(S(m_fd), reinterpret_cast<char const*>(data + sent), static_cast<int>(len - sent), 0);
#elif defined(MSG_NOSIGNAL)
        auto n = ::send(S(m_fd), data + sent, len - sent, MSG_NOSIGNAL);
#else
        auto n = ::send(S(m_fd), data + sent, len - sent, 0);
#endif
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            m_err = "Gonderim hatasi";
            close();
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool Client::pump(int timeoutMs) {
    if (m_fd == -1) return false;
    int w = waitFd(S(m_fd), false, timeoutMs);
    if (w == 0) return true;
    if (w < 0) { m_err = "poll hatasi"; close(); return false; }
    // tüketilmiş kısmı ara sıra at
    if (m_rxPos > 0 && m_rxPos * 2 > m_rx.size()) {
        m_rx.erase(m_rx.begin(), m_rx.begin() + static_cast<std::ptrdiff_t>(m_rxPos));
        m_rxPos = 0;
    }
    uint8_t tmp[65536];
    for (int round = 0; round < 64; ++round) {  // tek seferde en fazla ~4 MB
#ifdef _WIN32
        int n = ::recv(S(m_fd), reinterpret_cast<char*>(tmp), sizeof(tmp), 0);
#else
        auto n = ::recv(S(m_fd), tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            m_err = n == 0 ? "Trainer baglantiyi kapatti" : "Okuma hatasi";
            close();
            return false;
        }
        m_rx.insert(m_rx.end(), tmp, tmp + n);
        if (waitFd(S(m_fd), false, 0) <= 0) break;  // başka veri yok
    }
    return true;
}

bool Client::popFrame(uint8_t& type, std::vector<uint8_t>& payload) {
    size_t avail = m_rx.size() - m_rxPos;
    if (avail < 5) return false;
    uint32_t len;
    std::memcpy(&len, m_rx.data() + m_rxPos, 4);
    if (len == 0 || len > (1u << 26)) { m_err = "Gecersiz cerceve"; close(); return false; }
    if (avail < 4 + size_t(len)) return false;
    type = m_rx[m_rxPos + 4];
    payload.assign(m_rx.begin() + static_cast<std::ptrdiff_t>(m_rxPos + 5),
                   m_rx.begin() + static_cast<std::ptrdiff_t>(m_rxPos + 4 + len));
    m_rxPos += 4 + len;
    if (m_rxPos == m_rx.size()) { m_rx.clear(); m_rxPos = 0; }
    return true;
}

bool Client::pollFrame(uint8_t& type, std::vector<uint8_t>& payload) {
    if (popFrame(type, payload)) return true;
    if (!pump(0)) return false;
    return popFrame(type, payload);
}

bool Client::sendFrame(uint8_t type, std::vector<uint8_t> const& payload) {
    std::vector<uint8_t> out;
    out.reserve(5 + payload.size());
    uint32_t len = static_cast<uint32_t>(payload.size() + 1);
    auto lp = reinterpret_cast<uint8_t const*>(&len);
    out.insert(out.end(), lp, lp + 4);
    out.push_back(type);
    out.insert(out.end(), payload.begin(), payload.end());
    return sendAll(out.data(), out.size());
}

bool Client::recvFrame(uint8_t& type, std::vector<uint8_t>& payload, int timeoutMs) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (true) {
        if (popFrame(type, payload)) return true;
        if (m_fd == -1) return false;
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) { m_err = "Trainer yanit vermedi (zaman asimi)"; close(); return false; }
        if (!pump(static_cast<int>(std::min<long long>(left, 200)))) return false;
    }
}

} // namespace rlnet
