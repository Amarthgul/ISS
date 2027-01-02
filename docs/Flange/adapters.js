// Lens mount → camera mount. Only include documented examples.
// solid = commercial adapter with infinity focus (including corrective optics).
// dashed = custom conversion or no infinity focus. Use null for an empty note.
const adapters = {
  "Canon FD": {
    "Canon EF": {
      line: "solid", product: "Fotodiox FD-EF-P",
      url: "https://fotodioxpro.com/products/fd-ef-p",
      note: "Requires additional corrective glass to mitigate the flange difference and achieve infinity focus."
    },
    "Leica M": {
      line: "solid", product: "Fotodiox FD-LM-6B",
      url: "https://fotodioxpro.com/products/fd-lm-6b",
      note: "No known adapter with rangefinder coupling. Live view or zone focusing is needed."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox FD-CRF-P",
      url: "https://fotodioxpro.com/products/fd-crf-p",
      note: "Use the adapter’s aperture control ring to engage the diaphragm."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox FD-L-DLXS",
      url: "https://fotodioxpro.com/products/fd-l-dlxs",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox FD-MFT",
      url: "https://fotodioxpro.com/products/fd-mft",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox FD-EFM",
      url: "https://fotodioxpro.com/products/fd-efm",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox FD-SNE",
      url: "https://fotodioxpro.com/products/fd-sne",
      note: "Focus manually and set the aperture on the lens."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox FD-FX",
      url: "https://fotodioxpro.com/products/fd-fx",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox FD-NKZ-P",
      url: "https://fotodioxpro.com/products/fd-nkz-p",
      note: null
    },
    "M39/LTS": {
      line: "solid", product: null,
      url: null,
      note: "The only adapter of this kind is manufactured by Canon so that their FD lenses can be adapted onto their L39 rangefinder bodies. No rangefinder coupling."
    }
  },

  "Leica M": {
    "Canon RF": {
      line: "solid", product: "Fotodiox LM-CRF-P",
      url: "https://fotodioxpro.com/products/lm-crf-p",
      note: "As of 2026, new adapters have provided auto focusing ability. Although do note that AF is achieved by block focusing, so floating element lenses like the newer ASPH Summilux and APO Summicron will not be performing at their best. "
    },
    "Leica L": {
      line: "solid", product: "Fotodiox LM-L-DLXS",
      url: "https://fotodioxpro.com/products/lm-l-dlxs",
      note: "No known AF adapter. Some offer electronic contact or close up extensions. "
    },
    "MFT": {
      line: "solid", product: "Fotodiox LM-MFT-P",
      url: "https://fotodioxpro.com/products/lm-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox LM-EFM-P",
      url: "https://fotodioxpro.com/products/lm-efm-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox LM-SNE-P",
      url: "https://fotodioxpro.com/products/lm-sne-p",
      note: "There are existing adapters that provides auto focusing ability. Although do note that focusing is achieved by block focusing, so floating element lenses like the newer ASPH Summilux and APO Summicron will not be performing at their best. "
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox LM-FX-P",
      url: "https://fotodioxpro.com/products/lm-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox LM-NKZ-P",
      url: "https://fotodioxpro.com/products/lm-nkz-p",
      note: "There are existing adapters like TechArt that provides auto focusing ability. Although do note that focusing is achieved by block focusing, so floating element lenses like the newer ASPH Summilux and APO Summicron will not be performing at their best. "
    },
    "Hasselblad X": {
      line: "solid", product: null,
      url: null,
      note: "As one would expect, coverage is not guaranteed. However, in many cases, the occlusion comes not from the lens but from the adapter itself, since the small Leica M mount inner diameter often clips the exit pupil of many lenses. "
    }
  },

  "Canon EF": {
    "Leica M": {
      line: "solid", product: "Fotodiox EF-LM",
      url: "https://fotodioxpro.com/products/ef-lm",
      note: "While most EF-M adapters are built for infinity focus and delegate focusing to the lens, there are also products that has a built-in focusing helicoid, with which it can achieve rangefinder coupling for 50mm lens. "
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox EF-GFX-FSN",
      url: "https://fotodioxpro.com/products/ef-gfx-fsn",
      note: "Some adapters offer electronic control of the lens. For shorter focal lengths, expect coverage issues. "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox EF-CRF-FSN",
      url: "https://fotodioxpro.com/products/ef-crf-fsn",
      note: "Supports electronic aperture, autofocus and stabilization with compatible lenses. Arguably the best AF adaptor option, many old EF lenses actually performs better on RF body thanks to the better electronics. "
    },
    "Leica L": {
      line: "solid", product: "Fotodiox EF-L-FSN",
      url: "https://fotodioxpro.com/products/ef-l-fsn",
      note: "Check the manufacturer’s compatibility list for electronic lens functions."
    },
    "MFT": {
      line: "solid", product: "Fotodiox EOS-MFT-Fusion",
      url: "https://fotodioxpro.com/products/eos-mft-fusion",
      note: "Electronic communication is available with compatible lenses and bodies. Speed booster is also available. "
    },
    "Canon EFM": {
      line: "solid", product: "Canon Mount Adapter EF-EOS M",
      url: "https://www.usa.canon.com/shop/p/mount-adapter-ef-eos-m",
      note: "Canon’s adapter retains electronic lens functions including autofocus and image stabilization."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox EF-SNE-P",
      url: "https://fotodioxpro.com/products/ef-sne-p",
      note: "Some electronic adapter with AF and aperture control exists. Although it might be cheaper to invest in native 3rd party lines since E mount has so many options. "
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox EF-FX-FSN",
      url: "https://fotodioxpro.com/products/ef-fx-fsn",
      note: "Check the manufacturer’s lens and body list for autofocus support."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox EF-NKZ-FSN",
      url: "https://fotodioxpro.com/products/ef-nkz-fsn",
      note: "Supports electronic lens functions on compatible combinations."
    },
    "Hasselblad X": {
      line: "solid", product: null,
      url: null,
      note: "Mostly only support manual focus. TechArt and some other manufacturers have electronic adapters that supports AF and aperture control. Do note that native X mount lenses are leaf shutter, so 3rd party lenses won't be able to use flash regardless (unless you are willing to attach an external leaf shutter)."
    }
  },

  "Mamiya RB": {
    "Nikon F": {
      line: "solid", product: "Fotodiox RBRZ-NKF-P",
      url: "https://fotodioxpro.com/products/rbrz-nkf-p",
      note: "Use the focusing helicoid built into the adapter."
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox RBRZ-EF-P",
      url: "https://fotodioxpro.com/products/rbrz-ef-p",
      note: "Use the focusing helicoid built into the adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox RBRZ-CRF-P",
      url: "https://fotodioxpro.com/products/rbrz-crf-p",
      note: "Use the focusing helicoid built into the adapter."
    }
  },

  "Mamiya RZ": {
    "Nikon F": {
      line: "solid", product: "Fotodiox RBRZ-NKF-P",
      url: "https://fotodioxpro.com/products/rbrz-nkf-p",
      note: "Use the focusing helicoid built into the adapter."
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox RBRZ-EF-P",
      url: "https://fotodioxpro.com/products/rbrz-ef-p",
      note: "Use the focusing helicoid built into the adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox RBRZ-CRF-P",
      url: "https://fotodioxpro.com/products/rbrz-crf-p",
      note: "Use the focusing helicoid built into the adapter."
    }
  },

  "Pentax 67": {
    "Nikon F": {
      line: "solid", product: "Fotodiox P67-NKF-P",
      url: "https://fotodioxpro.com/products/p67-nkf-p",
      note: null
    },
    "Pentax K": {
      line: "solid", product: "Fotodiox P67-PK-P",
      url: "https://fotodioxpro.com/products/p67-pk-p",
      note: null
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox P67-EF-P",
      url: "https://fotodioxpro.com/products/p67-ef-p",
      note: null
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox P67-GFX-SHT",
      url: "https://fotodioxpro.com/products/p67-gfx-sht",
      note: "Manual shift adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox P67-CRF-TR",
      url: "https://fotodioxpro.com/products/p67-crf-tr",
      note: "Manual tilt and shift adapter."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox P67-L-TR",
      url: "https://fotodioxpro.com/products/p67-l-tr",
      note: "Manual tilt and shift adapter."
    }
  },

  "Hasselblad V": {
    "Nikon F": {
      line: "solid", product: "Fotodiox HBV-NKF-P",
      url: "https://fotodioxpro.com/products/hbv-nkf-p",
      note: null
    },
    "Minolta/Sony A": {
      line: "solid", product: "Fotodiox HBV-SNA-P",
      url: "https://fotodioxpro.com/products/hbv-sna-p",
      note: null
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox HBV-EF-P",
      url: "https://fotodioxpro.com/products/hbv-ef-p",
      note: null
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox HBV-GFX-SHT",
      url: "https://fotodioxpro.com/products/hbv-gfx-sht",
      note: "Manual shift adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox HBV-CRF-P",
      url: "https://fotodioxpro.com/products/hbv-crf-p",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Fotodiox HBV-L-TR",
      url: "https://fotodioxpro.com/products/hbv-l-tr",
      note: "Manual tilt and shift adapter."
    },
    "MFT": {
      line: "solid", product: "Fotodiox HBV-MFT-P",
      url: "https://fotodioxpro.com/products/hbv-mft-p",
      note: null
    },
    "Hasselblad X": {
      line: "solid", product: "Fotodiox HBV-XCD-SHT",
      url: "https://fotodioxpro.com/products/hbv-xcd-sht",
      note: "This can be done either by a direct adapter or using a whole V mount camera as the intermediate. The latter would allow flash sync. Additionally, some of the adapters supports technical movements and are tilt shift adapters. "
    },
    "Hasselblad H": {
      line: "solid", product: "Fotodiox HBV-XCD-SHT",
      url: "https://fotodioxpro.com/products/hbv-xcd-sht",
      note: "Very expensive and bulky since the adapter needs a mechanism to wind the mechanical leaf shutter in V mount lenses. CFE lenses should be used. "
    },
    "Sony E": {
      line: "solid", product: "Fotodiox HBV-SNE-P",
      url: "https://fotodioxpro.com/products/hbv-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox HBV-FX-P",
      url: "https://fotodioxpro.com/products/hbv-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox HBV-NKZ-P",
      url: "https://fotodioxpro.com/products/hbv-nkz-p",
      note: null
    }
  },

  "Pentacon 6": {
    "Nikon F": {
      line: "solid", product: "Fotodiox P6-NKF",
      url: "https://fotodioxpro.com/products/p6-nkf",
      note: null
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox P6-EF",
      url: "https://fotodioxpro.com/products/p6-ef",
      note: null
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox P6-GFX-SHT",
      url: "https://fotodioxpro.com/products/p6-gfx-sht",
      note: "Manual shift adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox P6-CRF-TR",
      url: "https://fotodioxpro.com/products/p6-crf-tr",
      note: "Manual tilt and shift adapter."
    },
    "MFT": {
      line: "solid", product: "Fotodiox P6-MFT",
      url: "https://fotodioxpro.com/products/p6-mft",
      note: null
    }
  },

  "Pentax 645": {
    "Nikon F": {
      line: "solid", product: "Fotodiox P645-NKF-P",
      url: "https://fotodioxpro.com/products/p645-nkf-p",
      note: null
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox P645-EF-P",
      url: "https://fotodioxpro.com/products/p645-ef-p",
      note: null
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox P645-GFX-SHT",
      url: "https://fotodioxpro.com/products/p645-gfx-sht",
      note: "Manual shift adapter."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox P645-CRF-P",
      url: "https://fotodioxpro.com/products/p645-crf-p",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Fotodiox P645-L-TR",
      url: "https://fotodioxpro.com/products/p645-l-tr",
      note: "Manual tilt and shift adapter."
    },
    "MFT": {
      line: "solid", product: "Fotodiox P645-MFT-P",
      url: "https://fotodioxpro.com/products/p645-mft-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox P645-SNE-P",
      url: "https://fotodioxpro.com/products/p645-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox P645-FX-P",
      url: "https://fotodioxpro.com/products/p645-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox P645-NKZ-P",
      url: "https://fotodioxpro.com/products/p645-nkz-p",
      note: null
    }
  },

  "Contax 645": {
    "Nikon F": {
      line: "solid", product: "Fotodiox C645-NKF-P",
      url: "https://fotodioxpro.com/products/c645-nkf-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    },
    "Pentax K": {
      line: "solid", product: "Fotodiox C645-PK-P",
      url: "https://fotodioxpro.com/products/c645-pk-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox C645-EF-P",
      url: "https://fotodioxpro.com/products/c645-ef-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    }
  },

  "Mamiya 645": {
    "Nikon F": {
      line: "solid", product: "Fotodiox M645-NKF-P",
      url: "https://fotodioxpro.com/products/m645-nkf-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Pentax K": {
      line: "solid", product: "Fotodiox M645-PK-P",
      url: "https://fotodioxpro.com/products/m645-pk-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Minolta/Sony A": {
      line: "solid", product: "Fotodiox M645-SNA-P",
      url: "https://fotodioxpro.com/products/m645-sna-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Fuji GF": {
      line: "solid", product: "Fotodiox M645-GFX-SHT",
      url: "https://fotodioxpro.com/products/m645-gfx-sht",
      note: "Manual shift adapter for original Mamiya 645 lenses."
    },
    "MFT": {
      line: "solid", product: "Fotodiox M645-MFT-P",
      url: "https://fotodioxpro.com/products/m645-mft-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox M645-SNE-P",
      url: "https://fotodioxpro.com/products/m645-sne-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox M645-FX-P",
      url: "https://fotodioxpro.com/products/m645-fx-p",
      note: "For original Mamiya 645 lenses. Later Phase One lenses are excluded."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox M645-NKZ-SHT",
      url: "https://fotodioxpro.com/products/m645-nkz-sht",
      note: "Manual shift adapter for original Mamiya 645 lenses."
    }
  },

  "Mamiya 7": {
    "Fuji GF": {
      line: "solid", product: "Fotodiox M7-GFX-FSN",
      url: "https://fotodioxpro.com/products/m7-gfx-fsn",
      note: "Electronic aperture control is available with compatible Mamiya 7 lenses. Focus manually."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox M7-L-FSN",
      url: "https://fotodioxpro.com/products/m7-l-fsn",
      note: "Electronic aperture control is available with compatible Mamiya 7 lenses. Focus manually."
    },
    "Hasselblad X": {
      line: "solid", product: null,
      url: null,
      note: "Boryoza version supports aperture exif info."
    }
  },

  "Mamiya 6": {
    "Fuji GF": {
      line: "solid", product: "Fotodiox M6-GFX-FSN",
      url: "https://fotodioxpro.com/products/m6-gfx-fsn",
      note: "Electronic aperture control is available with compatible Mamiya 6 lenses. Focus manually."
    }
  },

  "T-mount": {
    "Nikon F": {
      line: "solid", product: "Fotodiox T2-NKF",
      url: "https://fotodioxpro.com/products/t2-nkf",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    },
    "Pentax K": {
      line: "solid", product: "Fotodiox T2-PK",
      url: "https://fotodioxpro.com/products/t2-pk",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox T2-EF",
      url: "https://fotodioxpro.com/products/t2-ef",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    },
    "MFT": {
      line: "solid", product: "Fotodiox T2-MFT",
      url: "https://fotodioxpro.com/products/t2-mft",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox T2-SNE",
      url: "https://fotodioxpro.com/products/t2-sne",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox T2-FX",
      url: "https://fotodioxpro.com/products/t2-fx",
      note: "Fits T and T2 screw mounts (M42 × 0.75). The M42 SLR thread has a different pitch."
    }
  },

  "Arri PL": {
    "Canon EF": {
      line: "solid", product: null,
      url: null,
      note: "Technically exists, but mostly in the form of specific rear mods for designated cine lenses. And often the mirror in the camera would have to be lifted during the entire process. "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox PL-CRF-P",
      url: "https://fotodioxpro.com/products/pl-crf-p",
      note: "Manual PL adapter. Check the lens’s rear protrusion against the camera’s available clearance."
    },
    "MFT": {
      line: "solid", product: "Fotodiox PL-MFT-P",
      url: "https://fotodioxpro.com/products/pl-mft-p",
      note: "Manual PL adapter. Check the lens’s rear protrusion against the camera’s available clearance."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox PL-FX-P",
      url: "https://fotodioxpro.com/products/pl-fx-p",
      note: "Manual PL adapter. Check the lens’s rear protrusion against the camera’s available clearance."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox PL-NKZ-P",
      url: "https://fotodioxpro.com/products/pl-nkz-p",
      note: "Manual PL adapter. Check the lens’s rear protrusion against the camera’s available clearance."
    }
  },

  "Leica S": {
    "Fuji GF": {
      line: "dashed", product: "Fotodiox LS-GFX-P",
      url: "https://fotodioxpro.com/products/ls-gfx-p",
      note: "Close focus only. This manual adapter cannot reach infinity."
    }
  },

  "Contax N": {
    "MFT": {
      line: "solid", product: "Fotodiox CN-MFT-P",
      url: "https://fotodioxpro.com/products/cn-mft-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox CN-SNE-P",
      url: "https://fotodioxpro.com/products/cn-sne-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox CN-FX-P",
      url: "https://fotodioxpro.com/products/cn-fx-p",
      note: "The adapter has its own iris. It does not drive the lens electronically."
    }
  },

  "Leica R": {
    "Canon EF": {
      line: "solid", product: "Fotodiox LR-EF-P",
      url: "https://fotodioxpro.com/products/lr-ef-p",
      note: null
    },
    "Leica M": {
      line: "solid", product: "Fotodiox LR-LM-6B",
      url: "https://fotodioxpro.com/products/lr-lm-6b",
      note: "Most adapters does not have rangefinder coupling. The ones that supports rangefinder coupling are a lot more expensive and only works for a designated focal length, often the 50mm. "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox LR-CRF-P",
      url: "https://fotodioxpro.com/products/lr-crf-p",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Urth Leica R to Leica L Lens Mount Adapter",
      url: "https://urth.co/products/leica-r-lens-mount-to-leica-l-camera-mount",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox LR-MFT-P",
      url: "https://fotodioxpro.com/products/lr-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox LR-EFM-P",
      url: "https://fotodioxpro.com/products/lr-efm-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox LR-SNE-P",
      url: "https://fotodioxpro.com/products/lr-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox LR-FX-P",
      url: "https://fotodioxpro.com/products/lr-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox LR-NKZ-P",
      url: "https://fotodioxpro.com/products/lr-nkz-p",
      note: null
    }
  },

  "Nikon F": {
    "Canon EF": {
      line: "solid", product: "Fotodiox NKG-EF-P",
      url: "https://fotodioxpro.com/products/nkg-ef-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "Leica M": {
      line: "solid", product: "Urth Nikon F to Leica M Lens Mount Adapter",
      url: "https://urth.co/products/nikon-f-lens-mount-to-leica-m-camera-mount",
      note: "Manual focus. No known adapter with rangefinder coupling. "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox NKG-CRF-P",
      url: "https://fotodioxpro.com/products/nkg-crf-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox NKG-L-DLXS",
      url: "https://fotodioxpro.com/products/nkg-l-dlxs",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "MFT": {
      line: "solid", product: "Fotodiox NKG-MFT-P",
      url: "https://fotodioxpro.com/products/nkg-mft-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox NKG-SNE-P",
      url: "https://fotodioxpro.com/products/nkg-sne-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox NKG-FX-P",
      url: "https://fotodioxpro.com/products/nkg-fx-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    },
    "C-mount": {
      line: "solid", product: "Urth Nikon F Lens Mount to C-Mount Camera",
      url: "https://urth.co/products/nikon-f-lens-mount-to-c-mount-camera",
      note: "Manual focus. Use a lens with its own aperture ring."
    },
    "Nikon 1/CX": {
      line: "solid", product: "Urth Nikon F to Nikon 1 Lens Mount Adapter",
      url: "https://urth.co/products/nikon-f-lens-mount-to-nikon-1-camera-mount",
      note: "Manual focus. Use a lens with its own aperture ring."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox NKG-NKZ-P",
      url: "https://fotodioxpro.com/products/nkg-nkz-p",
      note: "Manual adapter for Nikon F lenses with a mechanical diaphragm, including G types. No autofocus."
    }
  },

  "Olympus OM": {
    "Canon EF": {
      line: "solid", product: "Fotodiox OM-EF-P",
      url: "https://fotodioxpro.com/products/om-ef-p",
      note: null
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox OM-CRF-P",
      url: "https://fotodioxpro.com/products/om-crf-p",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Fotodiox OM-L-DLXS",
      url: "https://fotodioxpro.com/products/om-l-dlxs",
      note: "Retract the close-focus helicoid for infinity focus."
    },
    "MFT": {
      line: "solid", product: "Fotodiox OM-MFT-P",
      url: "https://fotodioxpro.com/products/om-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox OM-EFM-P",
      url: "https://fotodioxpro.com/products/om-efm-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox OM-SNE-P",
      url: "https://fotodioxpro.com/products/om-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox OM-FX-P",
      url: "https://fotodioxpro.com/products/om-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox OM-NKZ-P",
      url: "https://fotodioxpro.com/products/om-nkz-p",
      note: null
    }
  },

  "DKL": {
    "MFT": {
      line: "solid", product: "Fotodiox DKL-MFT-P",
      url: "https://fotodioxpro.com/products/dkl-mft-p",
      note: "Set the aperture on the adapter. Check compatibility with the specific Deckel lens."
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox DKL-EFM-P",
      url: "https://fotodioxpro.com/products/dkl-efm-p",
      note: "Set the aperture on the adapter. Check compatibility with the specific Deckel lens."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox DKL-SNE-P",
      url: "https://fotodioxpro.com/products/dkl-sne-p",
      note: "Set the aperture on the adapter. Check compatibility with the specific Deckel lens."
    }
  },

  "Contax C/Y": {
    "Nikon F": {
      line: "solid", product: "Urth Contax/Yashica to Nikon F Lens Mount Adapter",
      url: "https://urth.co/products/contax-yashica-c-y-lens-mount-to-nikon-f-camera-mount-with-optical-glass",
      note: "This version uses corrective glass to retain infinity focus."
    },
    "Minolta/Sony A": {
      line: "solid", product: "Fotodiox CY-SNA-P",
      url: "https://fotodioxpro.com/products/cy-sna-p",
      note: "The 1.4× corrective optic allows infinity focus. Removing it limits focus to close distances."
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox CY-EF",
      url: "https://fotodioxpro.com/products/cy-ef",
      note: null
    },
    "Leica M": {
      line: "solid", product: "Fotodiox CY-LM-6B",
      url: "https://fotodioxpro.com/products/cy-lm-6b",
      note: "No rangefinder coupling. Focus using live view or the distance scale."
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox CY-CRF-P",
      url: "https://fotodioxpro.com/products/cy-crf-p",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Urth Contax/Yashica to Leica L Lens Mount Adapter",
      url: "https://urth.co/products/contax-yashica-c-y-lens-mount-to-leica-l-camera-mount",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox CY-MFT-P",
      url: "https://fotodioxpro.com/products/cy-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox CY-EFM",
      url: "https://fotodioxpro.com/products/cy-efm",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox CY-SNE",
      url: "https://fotodioxpro.com/products/cy-sne",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox CY-FX-P",
      url: "https://fotodioxpro.com/products/cy-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox CY-NKZ-P",
      url: "https://fotodioxpro.com/products/cy-nkz-p",
      note: null
    }
  },

  "M42": {
    "Canon FD": {
      line: "solid", product: null,
      url: null,
      note: "Some latter M42 lenses has a pin for stopping down / DoF preview, the adapter often does not work well with that. No known adapter has the correct FD aperture control, so the FD body often thinks the lens is at f/5.6."
    },
    "Nikon F": {
      line: "solid", product: "Fotodiox M42-NKF-P-Gls",
      url: "https://fotodioxpro.com/products/m42-nkf-p-gls",
      note: "Corrective glass is required for infinity focus."
    },
    "Pentax K": {
      line: "solid", product: "Urth M42 to Pentax K Lens Mount Adapter",
      url: "https://urth.co/products/m42-lens-mount-to-pentax-k-camera-mount-1",
      note: null
    },
    "Minolta/Sony A": {
      line: "solid", product: "Fotodiox M42-SNA-P-V1",
      url: "https://fotodioxpro.com/products/m42-sna-p-v1",
      note: null
    },
    "Canon EF": {
      line: "solid", product: "Fotodiox M42-EF-P-V2",
      url: "https://fotodioxpro.com/products/m42-ef-p-v2",
      note: null
    },
    "Leica M": {
      line: "solid", product: "Fotodiox M42-LM-6B",
      url: "https://fotodioxpro.com/products/m42-lm-6b",
      note: "No rangefinder coupling by themselves. However, for 50mm lens, you could adapt it onto an M42-EF adapter and then onto a EF-M adapter that has rangefinder coupling:D "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox M42-CRF-P-V2",
      url: "https://fotodioxpro.com/products/m42-crf-p-v2",
      note: null
    },
    "Leica L": {
      line: "solid", product: "Urth M42 to Leica L Lens Mount Adapter",
      url: "https://urth.co/products/m42-lens-mount-to-leica-l-camera-mount",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox M42-MFT",
      url: "https://fotodioxpro.com/products/m42-mft",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Urth M42 Lens Mount to Canon EF-M Camera Mount",
      url: "https://urth.co/products/m42-lens-mount-to-canon-ef-m-camera-mount",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox M42-SNE-P-V2",
      url: "https://fotodioxpro.com/products/m42-sne-p-v2",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox M42-FX",
      url: "https://fotodioxpro.com/products/m42-fx",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox M42-NKZ-P-V2",
      url: "https://fotodioxpro.com/products/m42-nkz-p-v2",
      note: null
    },
    "Arri PL": {
      line: "solid", product: null,
      url: null,
      note: "The lens has to \"sink\" into the adapter. As such, the applicability is very limited; only some lenses with small rear (such as Helios-44 and 44-2) can be fitted in."
    },
    "Olympus OM": {
      line: "solid", product: null,
      url: null,
      note: "Very rare to find, corrective glass needed for infinity focus."
    },
    "Hasselblad X": {
      line: "solid", product: null,
      url: null,
      note: "The large distance allows some of these adapters to also become tilt-shift."
    }
  },

  "Pentax K": {
    "Canon RF": {
      line: "solid", product: "Fotodiox PKAF-CRF-P",
      url: "https://fotodioxpro.com/products/pkaf-crf-p",
      note: "Manual operation with a mechanical aperture control for compatible Pentax K lenses."
    },
    "Leica L": {
      line: "solid", product: "Urth Pentax K to Leica L Lens Mount Adapter",
      url: "https://urth.co/products/pentax-k-lens-mount-to-leica-l-camera-mount",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox PKAF-MFT",
      url: "https://fotodioxpro.com/products/pkaf-mft",
      note: "Manual operation with a mechanical aperture control for compatible Pentax K lenses."
    },
    "Canon EFM": {
      line: "solid", product: "Urth Pentax K to Canon EF-M Lens Mount Adapter",
      url: "https://urth.co/products/pentax-k-lens-mount-to-canon-ef-m-camera-mount",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox PK-SNE",
      url: "https://fotodioxpro.com/products/pk-sne",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox PK-FX",
      url: "https://fotodioxpro.com/products/pk-fx",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Urth Pentax K to Nikon Z Lens Mount Adapter",
      url: "https://urth.co/products/pentax-k-lens-mount-to-nikon-z-camera-mount",
      note: null
    }
  },

  "M39": {
    "Canon EF": {
      line: "dashed", product: "Fotodiox M39-EF",
      url: "https://fotodioxpro.com/products/m39-ef",
      note: "Mostly for Russian M39 × 1 SLR lenses. Some adapters are for close-ups only so check carefully."
    },
    "M42": {
      line: "solid", product: null,
      url: null,
      note: "Just one ring. Please be cautious and remember to periodically remove it, if the adapter ring and camera thread are of same material and are both uncoated, it might become permanently attached after a while. "
    }
  },

  "Exakta": {
    "Canon EF": {
      line: "solid", product: null,
      url: null,
      note: "While technically exists, the thin adapter often does not have enough space for a locking mechanism, which makes focusing quite hard as the lens could fall out of the adapter as you turning the focus ring..."
    },
    "Canon RF": {
      line: "solid", product: null,
      url: null,
      note: null
    },
    "Pentax K": {
      line: "solid", product: "Fotodiox EXA-PK-P",
      url: "https://fotodioxpro.com/products/exa-pk-p",
      note: "The 1.4× corrective optic allows infinity focus. Removing it limits focus to close distances."
    },
    "MFT": {
      line: "solid", product: "Fotodiox EXA-MFT-P",
      url: "https://fotodioxpro.com/products/exa-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox EXA-EFM-P",
      url: "https://fotodioxpro.com/products/exa-efm-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox EXA-SNE-P",
      url: "https://fotodioxpro.com/products/exa-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox EXA-FX-P",
      url: "https://fotodioxpro.com/products/exa-fx-p",
      note: null
    }
  },

  "Minolta/Sony A": {
    "Canon RF": {
      line: "solid", product: "Urth Sony A to Canon RF Lens Mount Adapter",
      url: "https://urth.co/products/sony-a-minolta-af-lens-mount-to-canon-rf-camera-mount",
      note: "Manual adapter for Sony A and Minolta AF lenses. Autofocus is unavailable."
    },
    "MFT": {
      line: "solid", product: "Fotodiox SNA-MFT",
      url: "https://fotodioxpro.com/products/sna-mft",
      note: "Manual adapter for Sony A and Minolta AF lenses. Autofocus is unavailable."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox SNA-SNE",
      url: "https://fotodioxpro.com/products/sna-sne",
      note: "Manual adapter for Sony A and Minolta AF lenses. Autofocus is unavailable."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox SNA-FX",
      url: "https://fotodioxpro.com/products/sna-fx",
      note: "Manual adapter for Sony A and Minolta AF lenses. Autofocus is unavailable."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox SNA-NKZ-P",
      url: "https://fotodioxpro.com/products/sna-nkz-p",
      note: "Manual adapter for Sony A and Minolta AF lenses. Autofocus is unavailable."
    }
  },

  "Minolta SR": {
    "Pentax K": {
      line: "solid", product: "Fotodiox MD-PK-P",
      url: "https://fotodioxpro.com/products/md-pk-p",
      note: "The 1.4× corrective optic allows infinity focus. Removing it limits focus to close distances."
    },
    "Leica M": {
      line: "solid", product: "Fotodiox MD-LM-6B",
      url: "https://fotodioxpro.com/products/md-lm-6b",
      note: "No rangefinder coupling. Focus using live view or the distance scale."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox MD-L-DLXS",
      url: "https://fotodioxpro.com/products/md-l-dlxs",
      note: "Retract the close-focus helicoid for infinity focus."
    },
    "MFT": {
      line: "solid", product: "Fotodiox MD-MFT-P",
      url: "https://fotodioxpro.com/products/md-mft-p",
      note: null
    },
    "Canon EFM": {
      line: "solid", product: "Fotodiox MD-EFM-P",
      url: "https://fotodioxpro.com/products/md-efm-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox MD-SNE",
      url: "https://fotodioxpro.com/products/md-sne",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox MD-FX-P",
      url: "https://fotodioxpro.com/products/md-fx-p",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox MD-NKZ-P",
      url: "https://fotodioxpro.com/products/md-nkz-p",
      note: null
    }
  },

  "Konica AR": {
    "Canon RF": {
      line: "solid", product: "Fotodiox AR-CRF-P",
      url: "https://fotodioxpro.com/products/ar-crf-p",
      note: null
    },
    "MFT": {
      line: "solid", product: "Fotodiox AR-MFT-P",
      url: "https://fotodioxpro.com/products/ar-mft-p",
      note: null
    },
    "Sony E": {
      line: "solid", product: "Fotodiox AR-SNE-P",
      url: "https://fotodioxpro.com/products/ar-sne-p",
      note: null
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox AR-FX",
      url: "https://fotodioxpro.com/products/ar-fx",
      note: null
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox AR-NKZ-P",
      url: "https://fotodioxpro.com/products/ar-nkz-p",
      note: null
    }
  },

  "Contax-RF": {
    "M39/LTS": {
      line: "solid", product: null,
      url: null,
      note: "Supports internal and external bayonets. Rangefinder coupling is not guaranteed. Most adapters does not have a coupling at all, and for the ones that do, it often is limited to 50mm lenses and the accuracy drops in close focus due to different effective focal lengths."
    },
    "Leica M": {
      line: "solid", product: "Fotodiox CBA-LM-PLS",
      url: "https://fotodioxpro.com/products/cba-lm-pls",
      note: "Same as M39/LTM but often a lot more expensive. Supports internal and external bayonets. Rangefinder coupling is not guaranteed. Most adapters does not have a coupling at all, and for the ones that do, it often is limited to 50mm lenses and the accuracy drops in close focus due to different effective focal lengths. "
    },
    "Canon RF": {
      line: "solid", product: "Fotodiox CBA-CRF-PLS",
      url: "https://fotodioxpro.com/products/cba-crf-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    },
    "Leica L": {
      line: "solid", product: "Fotodiox CBA-L-PLS",
      url: "https://fotodioxpro.com/products/cba-l-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    },
    "MFT": {
      line: "solid", product: "Fotodiox CBA-MFT-PLS",
      url: "https://fotodioxpro.com/products/cba-mft-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox CBA-SNE-PLS",
      url: "https://fotodioxpro.com/products/cba-sne-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox CBA-FX-PLS",
      url: "https://fotodioxpro.com/products/cba-fx-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    },
    "Nikon Z": {
      line: "solid", product: "Fotodiox CBA-NKZ-PLS",
      url: "https://fotodioxpro.com/products/cba-nkz-pls",
      note: "Supports both Contax RF bayonets. The adapter provides focusing for internal-bayonet lenses."
    }
  },

  "Nikon S": {
    "MFT": {
      line: "solid", product: "Fotodiox NKS-MFT",
      url: "https://fotodioxpro.com/products/nks-mft",
      note: "For Nikon S rangefinder lenses. Check the bayonet and focusing mechanism of your individual lens."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox NKS-SNE",
      url: "https://fotodioxpro.com/products/nks-sne",
      note: "For Nikon S rangefinder lenses. Check the bayonet and focusing mechanism of your individual lens."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox NKS-FX",
      url: "https://fotodioxpro.com/products/nks-fx",
      note: "For Nikon S rangefinder lenses. Check the bayonet and focusing mechanism of your individual lens."
    },
      "M39/LTS": {
      line: "solid", product: null,
      url: null,
      note: "Supports internal and external bayonets. Rangefinder coupling is not guaranteed. Most adapters does not have a coupling at all, and for the ones that do, it often is limited to 50mm lenses and the accuracy drops in close focus due to different effective focal lengths."
    },
    "Leica M": {
      line: "solid", product: null,
      url: null,
      note: "Same as M39/LTS but often a lot more expensive. Supports internal and external bayonets. Rangefinder coupling is not guaranteed. Most adapters does not have a coupling at all, and for the ones that do, it often is limited to 50mm lenses and the accuracy drops in close focus due to different effective focal lengths."
    }
  },

  "Olympus PenF": {
    "MFT": {
      line: "solid", product: "Fotodiox PNF-MFT",
      url: "https://fotodioxpro.com/products/pnf-mft",
      note: "For the original half-frame Pen F SLR system."
    },
    "Sony E": {
      line: "solid", product: "Fotodiox PNF-SNE",
      url: "https://fotodioxpro.com/products/pnf-sne",
      note: "For the original half-frame Pen F SLR system."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox PNF-FX",
      url: "https://fotodioxpro.com/products/pnf-fx",
      note: "For the original half-frame Pen F SLR system."
    }
  },

  "M39/LTS": {
    "Leica M": {
      line: "solid", product: "Fotodiox L39-50-LM",
      url: "https://fotodioxpro.com/products/m39-50-lm",
      note: "For Leica thread mount rangefinder lenses. There are typically 3 versions of such adapter, each activates a different frame line. The usual convention is 50-75, 35-135, and 28-90. Also check your M camera, it might not have that frame line at all. "
    },
    "Sony E": {
      line: "solid", product: "Fotodiox L39-SNE-P",
      url: "https://fotodioxpro.com/products/l39-sne-p",
      note: "For Leica thread mount rangefinder lenses (LTM)."
    },
    "Fuji XF": {
      line: "solid", product: "Urth M39 to Fujifilm X Lens Mount Adapter",
      url: "https://urth.co/products/m39-lens-mount-to-fujifilm-x-camera-mount",
      note: "For Leica thread mount rangefinder lenses (LTM)."
    },
    "Nikon Z": {
      line: "solid", product: "Urth M39 to Nikon Z Lens Mount Adapter",
      url: "https://urth.co/products/m39-lens-mount-to-nikon-z-camera-mount",
      note: "For Leica thread mount rangefinder lenses (LTM)."
    },
    "Canon RF": {
      line: "solid", product: null,
      url: null,
      note: "For Leica thread mount rangefinder lenses (LTM)."
    },
    "Leica L": {
      line: "solid", product: null,
      url: null,
      note: "For Leica thread mount rangefinder lenses (LTM)."
    },
    "MFT": {
      line: "solid", product: null,
      url: null,
      note: "For Leica thread mount rangefinder lenses (LTM)."
    }
  },

  "C-mount": {
    "MFT": {
      line: "solid", product: "Urth C-Mount Lens to Micro Four Thirds Camera",
      url: "https://urth.co/products/c-mount-lens-to-micro-four-thirds-camera",
      note: "The adapter and lens \"sinks\" into the MFT mount. Small-format lenses may vignette or lacks coverage."
    },
    "Fuji XF": {
      line: "solid", product: "Fotodiox C-FX",
      url: "https://fotodioxpro.com/products/c-fx",
      note: "Check lens barrel clearance and image circle. Small-format lenses may vignette."
    },
    "Canon EFM": {
      line: "solid", product: null,
      url: null,
      note: "Check lens barrel clearance and image circle. Small-format lenses may vignette."
    },
    "Canon EF": {
      line: "dashed", product: null,
      url: null,
      note: "Does not have infinity focus and almost certainly does not cover 24x36mm full frame. But such adapter does exist. "
    },
    "Sony E": {
      line: "solid", product: null,
      url: null,
      note: "Check lens barrel clearance and image circle. Small-format lenses may vignette. Likely only covers the APSC cameras. "
    }
  },

  "Sony E": {
    "Nikon Z": {
      line: "solid", product: "Fotodiox SNE-NKZ-FSN",
      url: "https://fotodioxpro.com/products/sne-nkz-fsn",
      note: "For full-frame Nikon Z cameras only. Autofocus and electronic is possible but would depend on lens compatibility and the camera's firmware."
    }
  },

  "Kiev/Salyut":{
    "Hasselblad V": {
      line: "dashed", product:  null,
      url: null,
      note: "Requires minor modding and only works for 200/2000 series due to the lack of leaf shutter. "
    }
  },

  "Fuji XF": {
     "Nikon Z": {
      line: "solid", product: null,
      url: null,
      note: "Version with electronic contacts supports aperture control and AF."
    }
  },

  "Fuji GF": {
     "Hasselblad X": {
      line: "solid", product: null,
      url: null,
      note: "Boryoza offers two adapter models that supports aperture and AF control. Although due to the lack of a leaf shutter, GFX lenses does not support flash sync on Hasselblad X bodies."
    }
  },

  "Rollei QBM": {
    "Leica M": { line: "solid", product: null, url: null, note: null },
    "Canon EF": {line: "solid", product: null, url: null, note: "Might require manual adjust to push the aperture ping into the adapter." },
    "Canon RF": { line: "solid", product: null, url: null, note: null },
    "Canon EFM": { line: "solid", product: null, url: null, note: null },
    "Nikon Z": { line: "solid", product: null, url: null, note: null },
    "Sony E": { line: "solid", product: null, url: null, note: null },
    "MFT": { line: "solid", product: null, url: null, note: null },
    "Fuji XF": { line: "solid", product: null, url: null, note: null },
    "Leica L": { line: "solid", product: null, url: null, note: null },
    "Fuji GF": { line: "solid", product: null, url: null, note: null },
    "Hasselblad X": { line: "solid", product: null, url: null, note: null }
  },

  "Icarex BM": {
    "Leica M": { line: "solid", product: null, url: null, note: "No known adapter has rangefinder coupling, although it can be achieve by routing to Canon EF (only works for 50mm)." },
    "Canon EF": { line: "solid", product: null, url: null, note: null },
    "Canon RF": { line: "solid", product: null, url: null, note: null },
    "Canon EFM": { line: "solid", product: null, url: null, note: null },
    "Nikon Z": { line: "solid", product: null, url: null, note: null },
    "Sony E": { line: "solid", product: null, url: null, note: null }
  }
};

// Body → lens index. Both directions share the records above.
const inboundAdapters = {};
for (const [lens, bodies] of Object.entries(adapters)) {
  for (const [body, adapter] of Object.entries(bodies)) {
    (inboundAdapters[body] ??= {})[lens] = adapter;
  }
}
