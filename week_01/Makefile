CC = gcc
CFLAGS = -Wall -Wextra -O3 -pthread
LDFLAGS = -lm
TARGET = output
SRC = matrix_st.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
