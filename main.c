#include <stdio.h>
#include <windows.h>
#include <stdbool.h>
// SetConsoleOutputCP(65001)

int main()
{
    // SetConsoleOutpPutCP(65001);
    // this is my first program :)
    int age = 0;
    float gpa = 0.0f;
    char grade = '\0';
    char name[30] = "";

    printf("%d\n", age);
    printf("%f\n", gpa);
    printf("%c\n", grade);
    printf("%s\n", name);

    return 0;
}
