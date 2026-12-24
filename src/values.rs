//! The enums that mirror API vocabularies.
//!
//! `api_enum!` states each wire string once. A `closed` vocabulary is one the
//! caller sends: a value outside it cannot be written. An `open` one is what
//! the API sends back, where an unknown value is kept rather than refused.

macro_rules! api_enum {
    (@base $(#[$enum_doc:meta])* $name:ident { $($(#[$doc:meta])* $variant:ident => $s:literal),* $(,)? }) => {
        $(#[$enum_doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $name { $($(#[$doc])* $variant),* }
        impl $name {
            /// Every value, in documentation order.
            pub const ALL: &'static [$name] = &[$($name::$variant),*];
            /// The string this value takes on the wire.
            pub fn as_str(self) -> &'static str {
                match self { $($name::$variant => $s),* }
            }
            /// The value a wire string names, if it names one.
            pub fn from_wire(s: &str) -> Option<Self> {
                match s { $($s => Some($name::$variant),)* _ => None }
            }
        }
        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }
    };
    (closed $(#[$enum_doc:meta])* $name:ident { $($(#[$doc:meta])* $variant:ident => $s:literal),* $(,)? }) => {
        api_enum! { @base $(#[$enum_doc])* $name { $($(#[$doc])* $variant => $s),* } }
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = <std::borrow::Cow<'de, str> as serde::Deserialize>::deserialize(d)?;
                $name::from_wire(&s).ok_or_else(|| {
                    serde::de::Error::unknown_variant(&s, &[$($s),*])
                })
            }
        }
    };
    (open $(#[$enum_doc:meta])* $name:ident / $known:ident { $($(#[$doc:meta])* $variant:ident => $s:literal),* $(,)? }) => {
        api_enum! { @base
            /// The documented values of the open vocabulary of the same name.
            $known { $($(#[$doc])* $variant => $s),* }
        }
        $(#[$enum_doc])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $name {
            /// A documented value.
            Known($known),
            /// A value newer than this crate, kept verbatim.
            Unrecognized(String),
        }
        impl $name {
            /// The string this value takes on the wire.
            pub fn as_str(&self) -> &str {
                match self { $name::Known(k) => k.as_str(), $name::Unrecognized(s) => s }
            }
        }
        impl From<$known> for $name {
            fn from(k: $known) -> Self { $name::Known(k) }
        }
        impl PartialEq<$known> for $name {
            fn eq(&self, other: &$known) -> bool { matches!(self, $name::Known(k) if k == other) }
        }
        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = <String as serde::Deserialize>::deserialize(d)?;
                Ok($known::from_wire(&s).map($name::Known).unwrap_or($name::Unrecognized(s)))
            }
        }
    };
}

pub(crate) use api_enum;

api_enum! { closed
    /// When a web search runs.
    SearchTrigger {
        /// Always.
        On => "on",
        /// When the model judges the question needs one.
        Auto => "auto",
    }
}

api_enum! { closed
    /// Who runs a web search; both keep no data.
    SearchProvider {
        /// Brave Search.
        Brave => "brave",
        /// Exa.
        Exa => "exa",
    }
}

api_enum! { open
    /// Why the model stopped.
    FinishReason / KnownFinishReason {
        /// It was done, or says so: Aion reports this too when it announced a
        /// function call and never made it.
        Stop => "stop",
        /// It reached a token limit.
        Length => "length",
        /// It waits for the results of its calls.
        ToolCalls => "tool_calls",
        /// A filter cut it.
        ContentFilter => "content_filter",
    }
}
