#include "message.hpp"

Message::Message(u16 height, u16 width, u16 depth)
  : sender_tile(height * (width + depth), Bitmask::InitialState::Zero)
  , recipient_tile(height * (width + depth), Bitmask::InitialState::Zero)
  , recipient_capture(height, Bitmask::InitialState::Zero)
  , recipient_feature(width, Bitmask::InitialState::Zero)
  , feature(-1)
  , features(width, Bitmask::InitialState::Zero)
  , signs(width, Bitmask::InitialState::Zero)
  , scope(-1)
  , code(-1)
{
}

// void
// Message::initialize(unsigned int height, unsigned int width, unsigned int depth)
// {
//         this->sender_tile.resize(height * (width + depth));
//         this->recipient_tile.resize(height * (width + depth));
//         this->recipient_capture.resize(height);
//         this->recipient_feature.resize(width);
//         this->features.resize(width);
//         this->signs.resize(width);
// }

void
Message::exploration(Bitmask const& sender,
                     Bitmask const& recipient_capture,
                     Bitmask const& recipient_feature,
                     int feature,
                     float scope,
                     float primary,
                     float secondary,
                     float tertiary)
{
        this->sender_tile = sender;
        this->recipient_capture = recipient_capture;
        this->recipient_feature = recipient_feature;

        if (feature != 0) {
                this->features.memzero();
                // this->features.clear();
                this->features.unsafe_set(std::abs(feature) - 1, true);
                this->signs.memzero();
                this->signs.unsafe_set(std::abs(feature) - 1, feature > 0);
        }

        this->scope = scope;

        this->code = Message::exploration_message;

        this->_primary = primary;
        this->_secondary = secondary;
        this->_tertiary = tertiary;
}

void
Message::exploitation(Bitmask const& sender,
                      Bitmask const& recipient,
                      Bitmask const& features,
                      float primary,
                      float secondary,
                      float tertiary)
{
        this->sender_tile = sender;
        this->recipient_tile = recipient;

        this->features = features;
        this->code = Message::exploitation_message;

        this->_primary = primary;
        this->_secondary = secondary;
        this->_tertiary = tertiary;
}

Message&
Message::operator=(Message const& other)
{
        this->sender_tile = other.sender_tile;
        this->recipient_tile = other.recipient_tile;
        this->recipient_capture = other.recipient_capture;
        this->recipient_feature = other.recipient_feature;
        this->feature = other.feature;
        this->features = other.features;
        this->signs = other.signs;
        this->scope = other.scope;
        this->code = other.code;
        this->_primary = other._primary;
        this->_secondary = other._secondary;
        this->_tertiary = other._tertiary;
        return *this;
};

bool
Message::operator<(Message const& other) const
{
        if (this->_primary != other._primary) {
                return this->_primary < other._primary;
        } else if (this->_secondary != other._secondary) {
                return this->_secondary < other._secondary;
        } else if (this->_tertiary != other._tertiary) {
                return this->_tertiary < other._tertiary;
        }
        return false;
}

bool
Message::operator>(Message const& other) const
{
        if (this->_primary != other._primary) {
                return this->_primary > other._primary;
        } else if (this->_secondary != other._secondary) {
                return this->_secondary > other._secondary;
        } else if (this->_tertiary != other._tertiary) {
                return this->_tertiary > other._tertiary;
        }
        return false;
}

bool
Message::operator<=(Message const& other) const
{
        if (this->_primary != other._primary) {
                return this->_primary < other._primary;
        } else if (this->_secondary != other._secondary) {
                return this->_secondary < other._secondary;
        } else if (this->_tertiary != other._tertiary) {
                return this->_tertiary < other._tertiary;
        }
        return true;
}

bool
Message::operator>=(Message const& other) const
{
        if (this->_primary != other._primary) {
                return this->_primary > other._primary;
        } else if (this->_secondary != other._secondary) {
                return this->_secondary > other._secondary;
        } else if (this->_tertiary != other._tertiary) {
                return this->_tertiary > other._tertiary;
        }
        return true;
}

bool
Message::operator==(Message const& other) const
{
        if (this->code != other.code) {
                return false;
        }
        switch (this->code) {
                case Message::exploration_message: {
                        return Bitmask::equal(sender_tile, other.sender_tile) &&
                               Bitmask::equal(recipient_capture, other.recipient_capture);

                        // return this->sender_tile ==
                        //          other.sender_tile &&
                        //        this->recipient_capture == other.recipient_capture;
                        // break;
                }
                case Message::exploitation_message: {
                        return Bitmask::equal(recipient_tile, other.recipient_tile);
                        // return this->recipient_tile == other.recipient_tile;
                        // break;
                }
                default: {
                        return false;
                        break;
                }
        }
}

size_t
Message::hash(void) const
{
        size_t seed = 0;
        switch (this->code) {
                case Message::exploration_message: {
                        seed ^= this->sender_tile.hash() + 0x9e3779b9 + (seed << 6) + (seed >> 2);
                        seed ^= this->recipient_capture.hash() + 0x9e3779b9 + (seed << 6) + (seed >> 2);
                        break;
                }
                case Message::exploitation_message: {
                        seed ^= this->recipient_tile.hash() + 0x9e3779b9 + (seed << 6) + (seed >> 2);
                        break;
                }
                default: {
                        break;
                }
        }
        return seed;
}