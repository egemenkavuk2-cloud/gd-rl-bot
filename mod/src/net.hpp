#pragma once
// Minimal, platformdan bağımsız TCP istemcisi.
// Bu başlık bilinçli olarak sistem başlıklarını içermez (winsock / windows.h çakışmasını önlemek için).
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rlnet {

class Client {
public:
    Client() = default;
    ~Client();
    Client(Client const&) = delete;
    Client& operator=(Client const&) = delete;

    // timeoutMs içinde bağlanamazsa false döner; hata mesajı lastError()'da.
    bool connect(std::string const& host, uint16_t port, int timeoutMs);
    void close();
    bool isOpen() const { return m_fd != -1; }

    // Çerçeve: [u32 len][u8 type][payload...]  (len = 1 + payload boyutu)
    bool sendFrame(uint8_t type, std::vector<uint8_t> const& payload);
    // timeoutMs içinde tam bir çerçeve okunamazsa false.
    bool recvFrame(uint8_t& type, std::vector<uint8_t>& payload, int timeoutMs);
    // Bloklamadan: gelmiş veriyi tampona al, tam bir çerçeve varsa döndür (true). Hata olursa isOpen() false olur.
    bool pollFrame(uint8_t& type, std::vector<uint8_t>& payload);

    std::string const& lastError() const { return m_err; }

private:
    bool sendAll(uint8_t const* data, size_t len);
    // En fazla timeoutMs bekleyip gelen veriyi m_rx'e ekler. false = bağlantı hatası.
    bool pump(int timeoutMs);
    bool popFrame(uint8_t& type, std::vector<uint8_t>& payload);

    int64_t m_fd = -1;
    std::vector<uint8_t> m_rx;
    size_t m_rxPos = 0;
    std::string m_err;
};

// Küçük yardımcı: little-endian ikili yazıcı/okuyucu
struct Writer {
    std::vector<uint8_t> buf;
    template <class T> void put(T v) {
        auto p = reinterpret_cast<uint8_t const*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void putBytes(uint8_t const* p, size_t n) { buf.insert(buf.end(), p, p + n); }
    void putStr(std::string const& s) {
        put<uint16_t>(static_cast<uint16_t>(s.size()));
        putBytes(reinterpret_cast<uint8_t const*>(s.data()), s.size());
    }
};

struct Reader {
    std::vector<uint8_t> const& buf;
    size_t pos = 0;
    explicit Reader(std::vector<uint8_t> const& b) : buf(b) {}
    template <class T> T get(T def = T{}) {
        if (pos + sizeof(T) > buf.size()) return def;
        T v;
        std::memcpy(&v, buf.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string getStr() {
        auto n = get<uint16_t>(0);
        if (pos + n > buf.size()) return {};
        std::string s(reinterpret_cast<char const*>(buf.data() + pos), n);
        pos += n;
        return s;
    }
};

} // namespace rlnet
