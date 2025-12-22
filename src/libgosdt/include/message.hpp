#ifndef MESSAGE_H
#define MESSAGE_H

#include <iostream>

#include "bitmask.hpp"

// Container for messages in the priority queue
// Messages priority dictates which vertex in the dependency graph will be
// worked on next
class Message
{
    public:
        static const char exploration_message = 0b00000000;  //
        static const char exploitation_message = 0b00000001; //

        Message(u16 height, u16 width, u16 depth);

        // void initialize(unsigned int height, unsigned int width, unsigned int depth);

        // @param sender: A tile used to identify the key to a parent vertex
        // @param recipient_capture: A bitmask indicating the captured points of a
        // child vertex
        // @param recipient_feature: A bitmask indicating the initial features of a
        // child vertex
        // @param feature: an integer indicating the feature used by the parent to
        // produce the child
        // @param scope: a float used to specify the risk tolerance of the parent to
        // the child
        // @param primary, secondar, tertiary: hierarchical priority values used to
        // order messages
        void exploration(Bitmask const& sender,
                         Bitmask const& recipient_capture,
                         Bitmask const& recipient_feature,
                         int feature,
                         float scope,
                         float primary = 0,
                         float secondary = 0,
                         float tertiary = 0);

        // @param sender: A tile used to identify the key to a child vertex
        // @param recipient: A tile used to identify the key to a parent vertex
        // @param feature: an integer indicating the feature used by the parent to
        // produce the child
        // @param primary, secondar, tertiary: hierarchical priority values used to
        // order messages
        void exploitation(Bitmask const& sender,
                          Bitmask const& recipient,
                          Bitmask const& features,
                          float primary = 0,
                          float secondary = 0,
                          float tertiary = 0);

        // Assignment operator used to transfer ownership of message data
        Message& operator=(Message const& other);

        // Comparison operators used to order messages in the priority queue
        bool operator==(Message const& other) const;
        bool operator<(Message const& other) const;
        bool operator>(Message const& other) const;
        bool operator<=(Message const& other) const;
        bool operator>=(Message const& other) const;

        size_t hash(void) const;

        Bitmask sender_tile;
        Bitmask recipient_tile;
        Bitmask recipient_capture;
        Bitmask recipient_feature;

        int feature;
        Bitmask features;
        Bitmask signs;
        float scope;

        char code;

    private:
        float _primary;
        float _secondary;
        float _tertiary;
};

#endif